# Contournement d'un défaut de Vela 5.1.0 : un RESCALE int8 -> int8 placé derrière un MaxPool dont il est le seul
# consommateur n'est pas exécuté par le NPU (cf. REQ-017, REQ-018, REQ-020).
#
# Constaté sur la carte le 2026-12-09 avec scripts/board/probe_npu.py : dans le SPPF du détecteur (couche 9),
# la branche du troisième max-pool arrive dans la concaténation sans son changement d'échelle (codes multipliés
# par 1,39, saturés à 127), alors que le modèle de référence TOSA l'applique. Tout ce qui suit s'en écarte :
# 65 à 75 % des codes des sorties de boîtes diffèrent. Les deux autres branches, dont le max-pool a un second
# consommateur (le max-pool suivant), sont justes.
#
# Le remède ne change aucun code calculé : un Quantizer int8 -> int8 (multiplication par une échelle positive,
# arrondi, saturation) est croissant, il commute donc avec un maximum. Le Quantizer est déplacé avant la suite
# de max-pools qu'il terminait, jusqu'à un tenseur qui a un autre consommateur :
#
#     … ─ MaxPool ─┬─ MaxPool ─ MaxPool ─ Quantizer ─ Concat        (avant : Quantizer ignoré par le NPU)
#                  └─ …
#     … ─ MaxPool ─┬─ Quantizer ─ MaxPool ─ MaxPool ─ Concat        (après : mêmes codes, par construction)
#                  └─ …
#
# Rien n'est modifié dans les dépôts du porteur : installer() enveloppe sdk.quantize, la réécriture se fait sur le
# graphe quantifié, avant l'export. Contrôle : scripts/npu/check_reecritures_tosa.py.
#
# Usage, avant sdk.export_model :  import rescale_maxpool ; bilan = rescale_maxpool.installer()
# puis bilan["rescale"] donne le nombre de Quantizers déplacés.
import aidge_core
from aidge_tosa.operators.Quantizer import quantizer_scales
from sdk_commun import sdk

MAXPOOLS = ("MaxPooling2D", "PaddedMaxPooling2D")


def consommateurs(noeud):
    """[(enfant, entrée de l'enfant)] branchés sur la sortie 0 du nœud."""
    return list(noeud.outputs()[0])


def chaine_de_maxpools(quantizer):
    """Les max-pools à un seul consommateur que termine ce Quantizer, du premier au dernier ; [] s'il n'y a rien
    à déplacer."""
    if quantizer.type() != "Quantizer":
        return []
    operateur = quantizer.get_operator()
    int8 = aidge_core.dtype.int8
    if operateur.get_input(0).dtype != int8 or operateur.get_output(0).dtype != int8:
        return []
    echelles = quantizer_scales(quantizer)
    if len(echelles) != 1 or echelles[0] <= 0:
        return []   # échelle par canal, ou qui ne serait pas croissante
    chaine, noeud = [], quantizer.get_parent(0)
    while noeud is not None and noeud.type() in MAXPOOLS and len(consommateurs(noeud)) == 1:
        entree, sortie = noeud.get_operator().get_input(0), noeud.get_operator().get_output(0)
        if list(entree.dims) != list(sortie.dims):
            break   # un max-pool qui réduit : le déplacement changerait la forme vue par le Quantizer
        chaine.insert(0, noeud)
        noeud = noeud.get_parent(0)
    return chaine


def deplacer(graphe):
    """Déplace chaque Quantizer int8 -> int8 qui termine une suite de max-pools avant cette suite. Rend leur
    nombre."""
    nombre = 0
    for quantizer in [n for n in graphe.get_nodes() if n.type() == "Quantizer"]:
        chaine = chaine_de_maxpools(quantizer)
        if not chaine:
            continue
        premier, dernier = chaine[0], chaine[-1]
        source, sortie_source = premier.input(0)
        if source is None:
            continue   # la suite part de l'entrée du graphe
        suivants = consommateurs(quantizer)
        source.remove_child(premier, sortie_source)
        dernier.remove_child(quantizer, 0)
        for enfant, entree in suivants:
            quantizer.remove_child(enfant, 0)
        source.add_child(quantizer, sortie_source, 0)
        quantizer.add_child(premier, 0, 0)
        for enfant, entree in suivants:
            dernier.add_child(enfant, 0, entree)
        nombre += 1
    return nombre


def installer():
    """Branche le déplacement juste après la quantification du SDK. Rend un bilan, rempli à l'export."""
    bilan = {"rescale": 0}
    quantifier = sdk.quantize

    def quantifier_puis_deplacer(modele, *arguments, **options):
        resultat = quantifier(modele, *arguments, **options)
        bilan["rescale"] += deplacer(modele)
        modele.forward_dims(allow_data_dependency=True)
        return resultat

    sdk.quantize = quantifier_puis_deplacer
    return bilan
