"""Décodage de référence des sorties brutes de YOLOv10 (branche one-to-one), en NumPy seul (cf. REQ-008 à REQ-012).

C'est la référence du décodeur C++ du M55 (``cpp/yolov10_decode/``), comparé à celle-ci par
``tests/check_yolov10_decode_cpp.py`` : le seuillage se fait d'abord sur les logits de classe ; le DFL et le
calcul des boîtes ne portent que sur les ancres retenues. La branche one-to-one n'a pas besoin de NMS en flottant ;
en int8, les scores ne prennent que quelques valeurs et des ancres voisines peuvent passer le seuil ensemble, d'où
la fusion optionnelle ``nms_iou`` (REQ-011). Module sans ``torch``, importable dans l'image Aidge.
"""

from __future__ import annotations

import numpy as np

STRIDES = (8, 16, 32)
REG_MAX = 16


def decode(outputs: dict, conf: float = 0.25, max_det: int = 20, cls_floor: float = 0.0,
           nms_iou: float | None = None, max_candidates: int | None = None) -> np.ndarray:
    """outputs : {"box_p8": [H, W, 64], "cls_p8": [H, W, nc], ...}, en flottant, NHWC, sans dimension de lot.

    ``cls_floor`` : plancher des logits de classe appliqué à l'export (``mountain.yolov10.RawOutputs``) ; les
    sorties de classe valent alors ``max(logit, -cls_floor) + cls_floor``.
    ``nms_iou`` : si donné, une détection est écartée quand son IoU avec une détection mieux notée de la même
    classe dépasse ce seuil (REQ-011). ``max_candidates`` : nombre de candidats gardés avant cette fusion, comme
    le tampon de taille fixe du décodeur C++.
    À score égal, l'ordre est celui du parcours : pas de 8, 16 puis 32, ligne par ligne.
    Renvoie ``[x1, y1, x2, y2, score, classe]`` par détection, en pixels de l'entrée, score décroissant.
    """
    logit_thr = np.log(conf / (1 - conf)) + cls_floor  # sigmoid(x) > conf  ⇔  x > logit(conf)
    dets = []
    for s in STRIDES:
        box, cls = outputs[f"box_p{s}"], outputs[f"cls_p{s}"]
        best = cls.max(-1)
        for y, x in zip(*np.nonzero(best > logit_thr)):
            d = box[y, x].reshape(4, REG_MAX)  # ordre des canaux : côté × 16 intervalles
            p = np.exp(d - d.max(-1, keepdims=True))
            ltrb = (p / p.sum(-1, keepdims=True)) @ np.arange(REG_MAX)  # espérance DFL
            cx, cy = x + 0.5, y + 0.5
            k = int(cls[y, x].argmax())
            dets.append([(cx - ltrb[0]) * s, (cy - ltrb[1]) * s, (cx + ltrb[2]) * s, (cy + ltrb[3]) * s,
                         1 / (1 + np.exp(cls_floor - cls[y, x, k])), k])
    dets.sort(key=lambda r: -r[4])  # tri stable : à score égal, l'ordre du parcours est gardé
    if max_candidates is not None:
        dets = dets[:max_candidates]
    if nms_iou is not None:
        gardees = []
        for d in dets:
            if len(gardees) == max_det:
                break
            if all(g[5] != d[5] or iou(g[:4], d[:4]) <= nms_iou for g in gardees):
                gardees.append(d)
        dets = gardees
    return np.array(dets[:max_det]).reshape(-1, 6)


def iou(a, b) -> float:
    """Intersection sur union de deux boîtes ``(x1, y1, x2, y2)``."""
    largeur = min(a[2], b[2]) - max(a[0], b[0])
    hauteur = min(a[3], b[3]) - max(a[1], b[1])
    if largeur <= 0 or hauteur <= 0:
        return 0.0
    inter = largeur * hauteur
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))
