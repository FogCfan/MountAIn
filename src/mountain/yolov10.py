"""YOLOv10 réduit à ses sorties brutes, pour l'Ethos-U55 (cf. REQ-008, REQ-020, REQ-024).

Le graphe exporté s'arrête avant le décodage : TopK, DFL et sigmoïde ne passent pas sur le NPU, et le firmware du
SDK n'a que l'opérateur Ethos-U. Le seuillage, le DFL et le calcul des boîtes se font donc sur le M55, pour les
seules ancres au-dessus du seuil (référence Python : ``tools/u55/yolov10_decode.py``).

Ce module importe ``torch`` et ``ultralytics`` : il ne sert que sur la machine qui exporte l'ONNX.
"""

from __future__ import annotations

import copy
import hashlib
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn

from . import config, paths

STRIDES = (8, 16, 32)
#: Noms des six sorties, dans l'ordre de l'export : boîtes puis classes, de l'échelle la plus fine à la plus grossière.
NOMS_SORTIES = [f"{genre}_p{stride}" for stride in STRIDES for genre in ("box", "cls")]


class RawOutputs(nn.Module):
    """Retire TopK et le décodage DFL : ne sort que les distributions de boîtes et les logits de classes bruts de la
    branche one-to-one pour chaque échelle (6 tenseurs). Chaque sortie a sa propre quantification int8.

    ``plancher`` borne par le bas les logits de classe : la sortie vaut ``max(logit, -plancher) + plancher``,
    toujours positive. Sans cela, les logits très négatifs des ancres de fond (la quasi-totalité de l'image)
    étirent la plage à quantifier, et le pas de quantification dépasse 1,5 logit : le rappel du graphe int8
    tombe de 93 % à 83 %, contre 86 % avec un plancher de 8 (mesuré le 2026-12-08 à 320 px sur 296 images,
    scripts/npu/sdk_eval_detector.py). Un plancher de 8 ne change aucun score au-dessus de
    sigmoid(-8) = 0,03 %. Il est obtenu en ajoutant ``plancher`` au biais de la dernière convolution, suivie
    d'un ReLU, que le NPU fusionne : les poids ne sont pas réentraînés. Le décodeur retranche ``plancher``.
    """

    def __init__(self, det, plancher: float = 0.0):
        super().__init__()
        self.layers, self.save, self.head = det.model, det.save, det.model[-1]
        self.plancher = plancher
        self.classes = nn.ModuleList(copy.deepcopy(branche) for branche in self.head.one2one_cv3)
        if plancher:
            for branche in self.classes:
                with torch.no_grad():
                    branche[-1].bias += plancher

    def forward(self, x):
        y = []
        for m in self.layers[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        outs = []
        for i, j in enumerate(self.head.f):
            classes = self.classes[i](y[j])
            outs += [self.head.one2one_cv2[i](y[j]), torch.relu(classes) if self.plancher else classes]
        return tuple(outs)


def poids_officiels() -> Path:
    """Poids officiels du détecteur dans ``models/detector/`` : téléchargés une fois, contrôlés à chaque appel.

    L'adresse et l'empreinte SHA-256 sont dans ``configs/detector.yaml``. Le modèle n'est jamais réentraîné.
    """
    modele = config.detector()["model"]
    chemin = paths.DETECTOR_PT
    if not chemin.exists():
        chemin.parent.mkdir(parents=True, exist_ok=True)
        print(f"téléchargement : {modele['weights_url']}", flush=True)
        requete = urllib.request.Request(modele["weights_url"], headers={"User-Agent": "mountain-detector/0.1"})
        with urllib.request.urlopen(requete, timeout=120) as reponse:
            chemin.write_bytes(reponse.read())
    empreinte = hashlib.sha256(chemin.read_bytes()).hexdigest()
    if empreinte != modele["weights_sha256"]:
        raise SystemExit(f"{chemin} : empreinte {empreinte}, {modele['weights_sha256']} attendue")
    return chemin


def charger_fusionne(poids: Path) -> nn.Module:
    """Modèle de détection d'Ultralytics, convolutions et normalisations fusionnées, branche one-to-one gardée."""
    from ultralytics import YOLO

    det = YOLO(str(poids)).model.float().eval()
    # Indiquer end2end avant la fusion, sinon fuse() supprime la branche one-to-one (sans NMS)
    det.model[-1].end2end = True
    return det.fuse(verbose=False)


def export_onnx(model: nn.Module, size: int | tuple[int, int], path: Path) -> None:
    """ONNX à entrée ``images`` (NCHW dans [0, 1]) et aux six sorties de ``NOMS_SORTIES``.

    Le plancher des logits de classe est noté dans les métadonnées de l'ONNX (``cls_logit_floor``) : les scripts
    d'export le lisent là et le transmettent au firmware par model_io.json.
    ``size`` : côté d'une entrée carrée, ou ``(hauteur, largeur)``, multiples de 32 (entrée 16:9).
    """
    import onnx
    import onnxslim

    hauteur, largeur = (size, size) if isinstance(size, int) else size
    with torch.no_grad():
        torch.onnx.export(model, torch.zeros(1, 3, hauteur, largeur), str(path), opset_version=17,
                          input_names=["images"], output_names=NOMS_SORTIES, dynamo=False)
    onnx_modele = onnxslim.slim(onnx.load(str(path)))
    onnx.helper.set_model_props(onnx_modele, {"cls_logit_floor": str(float(getattr(model, "plancher", 0.0)))})
    onnx.save(onnx_modele, str(path))
