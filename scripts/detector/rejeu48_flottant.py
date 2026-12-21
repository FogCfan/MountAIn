#!/usr/bin/env python3
"""Rappel du détecteur FLOTTANT (onnxruntime) sur les images du rejeu 48 (annexe Qualité).

« Animal retrouvé » = une détection de classe animal d'IoU >= 0,5 avec la boîte de référence (mountain.chain.noter).
Usage : python scripts/detector/rejeu48_flottant.py --taille 640 [--conf 0.25 0.15] [--out fichier.json]"""
import argparse
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "scripts" / "detector"))
from eval_camera_traps import detecteur_flottant  # noqa: E402
from mountain import paths  # noqa: E402
from mountain.chain import IOU_RETROUVE, iou  # noqa: E402
from mountain.preprocess import board_view  # noqa: E402
from mountain.yolov10_decode import decode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--taille", type=int, default=640)
ap.add_argument("--conf", type=float, nargs="+", default=[0.25, 0.15])
ap.add_argument("--ref", type=Path, default=RACINE / "artifacts/res/ref_tosa_fond12_m8_640_c109.json")
ap.add_argument("--dataset", type=Path, default=RACINE / "data/datasets/inat/faune")
ap.add_argument("--out", type=Path)
a = ap.parse_args()
onnx = paths.SHARED_ROOT / f"models/detector/MDV6-yolov10-c_brut_{a.taille}_plancher8.onnx"
sorties, params, taille, _ = detecteur_flottant(onnx)
boites = {}
for l in (a.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines():
    e = json.loads(l)
    boites[e["image_entiere"]] = e["boite_entiere"]
ref = json.loads(a.ref.read_text(encoding="utf-8"))
res = {c: [] for c in a.conf}
for l in ref["lignes"]:
    vue, boite = board_view(a.dataset / l["image"], taille, boites[l["image"]])
    brut = sorties(vue)
    for c in a.conf:
        det = decode(brut, conf=c, max_det=20, cls_floor=params["plancher"], nms_iou=params["nms_iou"], max_candidates=1000)
        animaux = [d for d in det if int(d[5]) == 0]
        meilleur = max((iou(list(d[:4]), boite) for d in animaux), default=0.0)
        res[c].append({"image": l["image"], "cote_px": l["cote_px"], "iou": round(float(meilleur), 3), "retrouve": meilleur >= IOU_RETROUVE})
bilan = {str(c): {"retrouves": sum(r["retrouve"] for r in v), "images": len(v)} for c, v in res.items()}
print(a.taille, json.dumps(bilan))
if a.out:
    a.out.write_text(json.dumps({"taille": a.taille, "bilan": bilan, "lignes": {str(c): v for c, v in res.items()}}, indent=1), encoding="utf-8")
