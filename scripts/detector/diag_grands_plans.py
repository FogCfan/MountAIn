#!/usr/bin/env python3
"""Diagnostic « perte des grands plans en 640 » (annexe Qualité), sur PC.

Pour chaque image du rejeu 48 que la référence TOSA 640 n'a pas retrouvée (ou retrouvée à IoU < 0,5), passe le
détecteur flottant (onnxruntime) puis le TOSA int8, et montre : les détections de chacun, et sur la boîte de
référence les logits d'animal et les codes de sortie (saturation aux bornes int8) par pas, flottant contre int8.

Usage : python scripts/detector/diag_grands_plans.py [--ref artifacts/res/ref_tosa_fond12_m8_640_c109.json]
            [--detector exports/npu/exp-det640-2026-12-16] [--onnx models/detector/MDV6-yolov10-c_brut_640_plancher8.onnx]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "scripts" / "npu"))
sys.path.insert(0, str(RACINE / "scripts" / "detector"))

from mountain import chain, paths  # noqa: E402
from mountain.preprocess import board_view  # noqa: E402
from mountain.yolov10_decode import decode  # noqa: E402
from sdk_eval_chain import ModeleTosa  # noqa: E402
from eval_camera_traps import detecteur_flottant  # noqa: E402


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def ancres_dans_boite(boite, pas, taille):
    """Cellules (ligne, colonne) du pas dont le centre tombe dans le tiers central de la boîte."""
    cx, cy, w, h = (boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2, boite[2] - boite[0], boite[3] - boite[1]
    n = taille // pas
    cells = []
    for r in range(n):
        for c in range(n):
            x, y = (c + 0.5) * pas, (r + 0.5) * pas
            if abs(x - cx) <= max(w / 6, pas / 2) and abs(y - cy) <= max(h / 6, pas / 2):
                cells.append((r, c))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, default=RACINE / "artifacts/res/ref_tosa_fond12_m8_640_c109.json")
    ap.add_argument("--detector", type=Path, default=RACINE / "exports/npu/exp-det640-2026-12-16")
    ap.add_argument("--onnx", type=Path, help="défaut : models/detector/MDV6-yolov10-c_brut_<--taille>_plancher8.onnx")
    ap.add_argument("--taille", type=int, default=640)
    ap.add_argument("--dataset", type=Path, default=RACINE / "data/datasets/inat/faune")
    ap.add_argument("--images", nargs="*", help="sous-chaînes de noms d'image à traiter (défaut : les perdues de --ref)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--resume", action="store_true", help="n'imprime que la ligne de synthèse par image")
    a = ap.parse_args()

    if a.onnx is None:
        a.onnx = paths.SHARED_ROOT / f"models/detector/MDV6-yolov10-c_brut_{a.taille}_plancher8.onnx"
    ref = json.loads(a.ref.read_text(encoding="utf-8"))
    boites = {}
    for l in (a.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(l)
        boites[e["image_entiere"]] = e["boite_entiere"]
    tosa = ModeleTosa(a.detector, paths.ARTIFACTS / "cache_tosa")
    flottant, params, taille, _ = detecteur_flottant(a.onnx)
    p = tosa.io["params"]
    sortie = []
    for l in ref["lignes"]:
        if (a.images is not None and not any(n in l["image"] for n in a.images)) or \
                (a.images is None and l["iou"] >= 0.5):
            continue
        vue, boite = board_view(a.dataset / l["image"], taille, boites[l["image"]])
        codes = chain.image_codes(vue, tosa.io)
        brutes = tosa(codes)
        i8 = chain.detector_outputs(brutes, tosa.io, taille)
        fl = flottant(vue)
        rec = {"image": l["image"], "espece": l["espece"], "cote_px": l["cote_px"], "boite_ref": [round(v, 1) for v in boite]}
        for nom, sorties in (("flottant", fl), ("int8", i8)):
            det = decode(sorties, conf=0.25, max_det=300, cls_floor=p["cls_logit_floor"], nms_iou=p["nms_iou"], max_candidates=1000)
            det_bas = decode(sorties, conf=0.05, max_det=300, cls_floor=p["cls_logit_floor"], nms_iou=p["nms_iou"], max_candidates=1000)
            def meilleure(d):
                if len(d) == 0:
                    return None
                k = max(range(len(d)), key=lambda j: iou(d[j][:4], boite))
                return {"iou": round(iou(d[k][:4], boite), 3), "score": round(float(d[k][4]), 3), "classe": int(d[k][5]),
                        "boite": [round(float(v), 1) for v in d[k][:4]]}
            rec[nom] = {"n_0.25": len(det), "n_0.05": len(det_bas), "meilleure_0.25": meilleure(det),
                        "meilleure_0.05": meilleure(det_bas),
                        "score_max_0.05": round(float(max((d[4] for d in det_bas), default=0)), 3)}
        # logits d'animal et codes aux ancres de la boîte de référence
        ancres = {}
        for pas in (8, 16, 32):
            cells = ancres_dans_boite(boite, pas, taille)
            if not cells:
                continue
            cls_f = np.array([fl[f"cls_p{pas}"][r, c] for r, c in cells])           # [n, 3]
            cls_i = np.array([i8[f"cls_p{pas}"][r, c] for r, c in cells])
            bx_f = np.array([fl[f"box_p{pas}"][r, c] for r, c in cells])            # [n, 64]
            bx_i = np.array([i8[f"box_p{pas}"][r, c] for r, c in cells])
            echelle_c = tosa.io["outputs"][{8: 1, 16: 3, 32: 5}[pas]]["dequantize_scale"]
            echelle_b = tosa.io["outputs"][{8: 0, 16: 2, 32: 4}[pas]]["dequantize_scale"]
            code_cls = np.round(cls_i / echelle_c).astype(int)
            code_box = np.round(bx_i / echelle_b).astype(int)
            k = int(np.argmax(cls_f[:, 0]))
            ancres[f"p{pas}"] = {
                "cellules": len(cells),
                "animal_logit_flottant_max": round(float(cls_f[:, 0].max()), 2),
                "animal_logit_int8_max": round(float(cls_i[:, 0].max()), 2),
                "animal_logit_int8_a_l_ancre_flottant_max": round(float(cls_i[k, 0]), 2),
                "code_cls_animal_min_max": [int(code_cls[:, 0].min()), int(code_cls[:, 0].max())],
                "pas_logit": round(float(echelle_c), 3),
                "code_box_min_max": [int(code_box.min()), int(code_box.max())],
                "box_codes_satures_%": round(100.0 * float(np.mean((code_box <= -127) | (code_box >= 127))), 1),
                "box_ecart_moyen_flottant_int8": round(float(np.abs(bx_f - bx_i).mean()), 3),
                "box_ecart_max_flottant_int8": round(float(np.abs(bx_f - bx_i).max()), 3),
            }
        rec["ancres"] = ancres
        sortie.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    if a.out:
        a.out.write_text(json.dumps(sortie, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
