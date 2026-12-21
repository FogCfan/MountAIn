# SiLU quantifié en une seule table (TOSA TABLE) pour l'Ethos-U (cf. REQ-017, REQ-019, REQ-020).
#
# Dans le graphe quantifié d'Aidge, un SiLU (x · sigmoïde(x)) devient, à partir du tenseur int8 X sorti de la
# convolution :
#
#     X ─ Quantizer « Res » (RESCALE int8 → int8) ─────────────┐
#     X ─ QuantizedSigmoid (TABLE, abaissement du fork) ─ Mul (int8 × int8 → int32) ─ Quantizer (RESCALE → int8)
#
# soit quatre opérateurs TOSA. Or tous ne dépendent que du code int8 de X : le tout est une fonction de 256
# valeurs. Ce module les remplace par un seul TABLE, dont les valeurs sont celles que rendent les quatre
# opérateurs, calculées en entiers comme le fait TOSA : le modèle de référence TOSA rend donc les mêmes codes
# qu'avant, et le NPU n'a plus qu'une table à lire. Mesuré sur la carte le 2026-12-09, détecteur en 320 px :
# 43,3 ms -> 31,2 ms, arène 824 Ko -> 723 Ko. (L'écart entre le NPU et le modèle de référence TOSA ne venait pas
# des SiLU, contrairement à ce que disait la note du 2026-12-08 : voir scripts/npu/rescale_maxpool.py.)
#
# Rien n'est modifié dans les dépôts du porteur : installer() enveloppe la passe du fork qui abaisse les
# sigmoïdes (aidge_tosa.export, pass_quantized_sigmoid_to_table). C'est le bon moment, après le passage en NHWC :
# appliqué avant, un tel abaissement décuple l'estimation de SRAM de Vela (commentaire du fork).
#
# Usage, avant sdk.export_model :  import silu_table ; bilan = silu_table.installer()
# puis bilan["silu"] donne le nombre de SiLU remplacés. Contrôle : scripts/npu/check_reecritures_tosa.py.
import importlib

import numpy as np

import aidge_core
import tosa_serializer as ts
from aidge_core.export_utils import get_node_from_metaop
from aidge_tosa import ExportLibTOSA, ExportNodeTOSA, dtype_converter
from aidge_tosa.export_utils import create_tosa_out_tensor
from aidge_tosa.operators.Quantizer import compute_multiplier_and_shift, quantizer_scales

TYPE = "QuantizedSiLU"
CODES = np.arange(-128, 128, dtype=np.int64)   # TOSA lit table[code + 128]


def rescale(valeurs, echelle, nom):
    """TOSA RESCALE vers int8, tel que l'exporte le Quantizer du fork : scale32, arrondi simple, zéros nuls."""
    multiplicateurs, decalages = compute_multiplier_and_shift([echelle], 32, nom, saturating_int8_output=True)
    m, s = int(multiplicateurs[0]), int(decalages[0])
    return np.clip((valeurs.astype(np.int64) * m + (1 << (s - 1))) >> s, -128, 127)


def table_sigmoide(noeud):
    """La table du QuantizedSigmoid du fork (operators/QuantizedSigmoid.py), recalculée à l'identique."""
    sigmoide = get_node_from_metaop(noeud, "Sigmoid")[0]
    avant = quantizer_scales(sigmoide.get_parent(0))
    apres = quantizer_scales(list(sigmoide.get_children())[0])
    if len(avant) != 1 or len(apres) != 1:
        raise NotImplementedError(f"{noeud.name()} : sigmoïde à échelle par canal")
    valeurs = 1.0 / (1.0 + np.exp(-CODES.astype(np.float64) * avant[0])) * apres[0]
    return np.clip(np.floor(valeurs + 0.5), -128, 127).astype(np.int64)


def table_silu(res, sigmoide, sortie, nom=""):
    """Code int8 de sortie du SiLU pour chacun des 256 codes d'entrée, par les opérations entières de TOSA."""
    x = rescale(CODES, quantizer_scales(res)[0], nom)             # Quantizer « Res »
    produit = x * table_sigmoide(sigmoide)                        # TABLE puis MUL (décalage 0), en int32
    return rescale(produit, quantizer_scales(sortie)[0], nom).astype(np.int8)


def membres(mul):
    """(Quantizer « Res », QuantizedSigmoid, Quantizer de sortie) si ce Mul est le produit d'un SiLU, sinon None."""
    if mul.type() != "Mul" or len(mul.get_parents()) != 2:
        return None
    res, sigmoide = mul.get_parent(0), mul.get_parent(1)
    enfants = list(mul.get_children())
    if res is None or sigmoide is None or len(enfants) != 1:
        return None
    sortie = enfants[0]
    if res.type() != "Quantizer" or sigmoide.type() != "QuantizedSigmoid" or sortie.type() != "Quantizer":
        return None
    source, source_sigmoide = res.get_parent(0), sigmoide.get_parent(0)
    if source is None or source_sigmoide is None or source.name() != source_sigmoide.name():
        return None   # les deux branches ne partent pas du même tenseur : pas une fonction d'un seul code
    if len(res.get_children()) != 1 or len(sigmoide.get_children()) != 1:
        return None   # une branche sert ailleurs : la garder
    if len(quantizer_scales(res)) != 1 or len(quantizer_scales(sortie)) != 1:
        return None   # échelle par canal : une seule table ne suffit pas
    int8 = aidge_core.dtype.int8
    if res.get_operator().get_input(0).dtype != int8 or sortie.get_operator().get_output(0).dtype != int8:
        return None
    return res, sigmoide, sortie


def fusionner(graphe):
    """Fusionne chaque SiLU du graphe en un méta-opérateur QuantizedSiLU. Rend leur nombre."""
    nombre = 0
    for mul in [n for n in graphe.get_nodes() if n.type() == "Mul"]:
        trouves = membres(mul)
        if trouves is None:
            continue
        nom = f"{mul.name()}_silu_table"
        sous_graphe = aidge_core.GraphView()
        for noeud in (*trouves, mul):
            sous_graphe.add(noeud, False)
        if not aidge_core.fuse_to_metaop(sous_graphe, TYPE):
            continue
        for noeud in graphe.get_nodes():
            if noeud.type() == TYPE and not noeud.name():
                noeud.set_name(nom)
        nombre += 1
    return nombre


# register_metaop inscrit aussi la recette dans la table de fusion qu'adapt_graph applique à chaque export : elle en
# est retirée aussitôt, comme le fait le fork pour QuantizedSigmoid. La fusion se fait par fusionner(), à la main.
RECETTE = "Quantizer->Mul#; QuantizedSigmoid-1>Mul#; Mul#->Quantizer"


@ExportLibTOSA.register_metaop(TYPE, RECETTE, aidge_core.ImplSpec(
    [aidge_core.IOSpec(aidge_core.dtype.any, aidge_core.dformat.any),
     aidge_core.IOSpec(aidge_core.dtype.any, aidge_core.dformat.any)],
    [aidge_core.IOSpec(aidge_core.dtype.any, aidge_core.dformat.any)]))
class QuantizedSiLU(ExportNodeTOSA):
    """SiLU sur int8, exporté en un seul TOSA TABLE."""

    def __init__(self, node):
        super().__init__(node)
        interieur = node.get_operator().get_micro_graph().get_nodes()
        mul = [n for n in interieur if n.type() == "Mul"]
        if len(mul) != 1:
            raise RuntimeError(f"{node.name()} : {len(mul)} Mul dans le méta-opérateur, un seul attendu")
        res, sigmoide, sortie = mul[0].get_parent(0), mul[0].get_parent(1), list(mul[0].get_children())[0]
        self.table = table_silu(res, sigmoide, sortie, node.name())

    def export(self, tosa_graph):
        entrees = self.inputs_name()
        types = [dtype_converter.aidge_to_tosa(t.dtype) for t in self.operator.get_inputs()]
        type_sortie = dtype_converter.aidge_to_tosa(self.operator.get_outputs()[0].dtype)
        if len(set(entrees)) != 1 or set(types) != {ts.DType.INT8} or type_sortie != ts.DType.INT8:
            raise NotImplementedError(f"{self.node.name()} : entrées {entrees} {types}, sortie {type_sortie} ; "
                                      "un SiLU int8 à une seule source est attendu")
        sortie = create_tosa_out_tensor(self, tosa_graph)
        table = tosa_graph.addConst([256], ts.DType.INT8, self.table, name=f"{self.node.name()}_table")
        attributs = ts.TosaSerializerAttribute()
        attributs.TableAttribute()
        tosa_graph.addOperator(ts.Op.TABLE, [entrees[0], table.name], [sortie.name], attributs)


ExportLibTOSA._fusion_registry.pop(TYPE, None)


def installer():
    """Branche la fusion des SiLU juste après l'abaissement des sigmoïdes du fork. Rend un bilan, rempli à
    l'export."""
    bilan = {"silu": 0}
    # aidge_tosa.export est la fonction export (aidge_tosa/__init__.py) : le module se prend par son nom complet
    module = importlib.import_module("aidge_tosa.export")
    abaisser_sigmoides = module.pass_quantized_sigmoid_to_table

    def abaisser_sigmoides_puis_silu(graphe):
        nombre = abaisser_sigmoides(graphe)
        bilan["silu"] += fusionner(graphe)
        return nombre

    module.pass_quantized_sigmoid_to_table = abaisser_sigmoides_puis_silu
    return bilan
