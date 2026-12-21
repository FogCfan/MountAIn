# Outils communs aux scripts qui exportent nos modèles par le SDK du porteur (sdk_export_classifier.py,
# sdk_eval_detector.py). À importer depuis un script du même dossier, dans l'image docker/aidge/.
import csv
from pathlib import Path

import numpy as np

import aidge_core  # à importer avant aidge_quantization (importé par le SDK)
from alif_aidge_sdk import export as sdk


class GrapheFlottant:
    """Le modèle flottant dans Aidge, chargé une fois pour toutes les images.

    Remplace onnxruntime, absent de l'image : ``installer()`` le branche aussi sur le SDK, qui s'en sert pour
    ajuster les échelles de sortie de model_io.json.
    """

    def __init__(self, onnx_path, dims):
        self.graphe = sdk.load_model(onnx_path, dims)
        self.ordonnanceur = aidge_core.SequentialScheduler(self.graphe)

    def __call__(self, array):
        self.ordonnanceur.forward(data=[sdk.to_tensor(np.asarray(array, dtype=np.float32))])
        return [np.array(noeud.get_operator().get_output(i)) for noeud, i in self.graphe.get_ordered_outputs()]

    def installer(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            sdk.run_float_onnx = lambda onnx_path, float_input, input_name=None: self(float_input)


def apparier(flottantes, codes):
    """Les sorties flottantes remises dans l'ordre des sorties quantifiées, d'après leur forme.

    Les deux graphes ne rangent pas toujours leurs sorties dans le même ordre, et n'ont pas toujours les mêmes
    (constaté avec les sondes de sdk_eval_detector.py --taps) : ``None`` là où le graphe flottant n'a pas de
    sortie de cette forme. À formes égales, l'ordre relatif est gardé.
    """
    formes = [tuple(np.asarray(c).shape) for c in codes]
    if [tuple(np.asarray(f).shape) for f in flottantes] == formes:
        return list(flottantes)
    restantes, rangees = list(flottantes), []
    for forme in formes:
        trouvee = next((i for i, f in enumerate(restantes) if tuple(np.asarray(f).shape) == forme), None)
        rangees.append(None if trouvee is None else restantes.pop(trouvee))
    return rangees


# Le SDK ajuste ses échelles de sortie en supposant les mêmes sorties, dans le même ordre, des deux côtés
_ajuster_du_sdk = sdk.fit_output_scales


def _ajuster_par_forme(flottantes, codes):
    return [0.0 if f is None else _ajuster_du_sdk([f], [c])[0] for f, c in zip(apparier(flottantes, codes), codes)]


sdk.fit_output_scales = _ajuster_par_forme


def ajuster_echelles(flottant, modele, arrays):
    """Échelle de déquantification de chaque sortie, par moindres carrés sur plusieurs images, et code maximal.

    Le SDK fait cet ajustement sur une seule image (``fit_output_scales``) : une sortie presque partout nulle y
    reçoit une échelle qui ne vaut rien. Les codes saturés (-128 et 127) sont écartés : la valeur flottante
    qu'ils remplacent peut être bien plus loin.
    """
    numerateur, denominateur, code_max = None, None, None
    for x in arrays:
        sorties = sdk.run_aidge(modele, sdk.quantize_input(x))
        if numerateur is None:
            numerateur, denominateur, code_max = [0.0] * len(sorties), [0.0] * len(sorties), [-128] * len(sorties)
        for i, (ref, codes) in enumerate(zip(apparier(flottant(x), sorties), sorties)):
            if ref is None:
                continue   # sonde sans équivalent flottant : échelle 0
            codes = np.asarray(codes, dtype=np.float64).ravel()
            ref = np.asarray(ref, dtype=np.float64).ravel()
            garde = (codes > -128) & (codes < 127)
            numerateur[i] += float(np.dot(codes[garde], ref[garde]))
            denominateur[i] += float(np.dot(codes[garde], codes[garde]))
            code_max[i] = max(code_max[i], int(codes.max()))
    return [n / d if d else 0.0 for n, d in zip(numerateur, denominateur)], code_max


def quantizer_de_sortie(noeud):
    """Le Quantizer qui fixe l'échelle d'une sortie : celui de la dernière convolution, en remontant le ReLU."""
    while noeud is not None and "Quantizer" not in noeud.type():
        parents = [p for p in noeud.get_parents() if p is not None and p.type() != "Producer"]
        noeud = parents[0] if len(parents) == 1 else None
    return noeud


def resserrer_sorties(modele, flottant, arrays, indices, plage):
    """Ramène la pleine échelle int8 des sorties ``indices`` à ``plage`` (en unités de la sortie flottante).

    Aidge règle l'échelle d'une sortie sur la plage de la convolution qui la produit, avant le ReLU. Pour les
    logits de classe du détecteur, cette plage est celle des ancres de fond (jusqu'à -300) : le pas de
    quantification dépasse 2 logits et les scores proches du seuil s'écrasent (mesuré le 2026-12-08, pas de 16
    et de 32). Les poids ne changent pas : seul le facteur d'échelle du Quantizer de sortie est multiplié, et
    ce qui dépasse ``plage`` sature. À appeler sur le graphe quantifié, avant l'export.

    Le facteur est appliqué en deux passes : la première part d'une échelle mal connue (les codes ne vont que de
    0 à 5), la seconde corrige avec une échelle ajustée sur des codes bien répartis. Renvoie les facteurs
    appliqués.
    """
    import aidge_quantization

    sorties = modele.get_ordered_outputs()
    facteurs = {i: 1.0 for i in indices}
    for _ in range(2):
        echelles, _ = ajuster_echelles(flottant, modele, arrays)
        for i in indices:
            if echelles[i] <= 0:
                raise RuntimeError(f"sortie {i} : échelle impossible à ajuster sur {len(arrays)} images")
            quantizer = quantizer_de_sortie(sorties[i][0])
            if quantizer is None:
                raise RuntimeError(f"sortie {i} : pas de Quantizer en amont de {sorties[i][0].name()}")
            facteur = echelles[i] / (plage / 127.0)
            aidge_quantization.multiply_scaling_factor(quantizer, facteur)
            facteurs[i] *= facteur
    return facteurs


def operateurs_tflite(chemin):
    """Opérateurs du modèle compilé par Vela : « ethos-u » pour ce qui tourne sur le NPU, sinon le nom TFLite.

    Le firmware du SDK n'enregistre que l'opérateur Ethos-U : la liste doit valoir ``["ethos-u"]``.
    """
    from ethosu.vela.tflite.BuiltinOperator import BuiltinOperator
    from ethosu.vela.tflite.Model import Model

    noms = {v: k for k, v in vars(BuiltinOperator).items() if isinstance(v, int)}
    modele = Model.GetRootAsModel(Path(chemin).read_bytes(), 0)
    graphe = modele.Subgraphs(0)
    operateurs = []
    for i in range(graphe.OperatorsLength()):
        code = modele.OperatorCodes(graphe.Operators(i).OpcodeIndex())
        operateurs.append(code.CustomCode().decode() if code.CustomCode()
                          else noms.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode())))
    return operateurs


def resume_vela(out):
    """Estimations de Vela pour un dossier d'export : temps, SRAM, MRAM, et opérateurs du modèle compilé."""
    with open(sorted((Path(out) / "output").glob("*_summary_*.csv"))[0]) as f:
        vela = next(csv.DictReader(f))
    operateurs = operateurs_tflite(Path(out) / "output" / "model_vela.tflite")
    return {"ms": round(float(vela["inference_time"]) * 1e3, 2),
            "sram_kib": round(float(vela["sram_memory_used"]), 1),
            "mram_kib": round(float(vela["off_chip_flash_memory_used"]), 1),
            "operateurs_tflite": operateurs, "tout_sur_npu": operateurs == ["ethos-u"]}
