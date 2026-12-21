"""Évaluation en flottant d'un classifieur à 11 classes (10 espèces + fond) (PC, sans int8).

- top-1 sur les 10 espèces du test (une imagette prédite « fond » compte faux), comparé à la référence ``--ref`` ;
- part des imagettes de vrais animaux du test classées « fond » ;
- part des fausses détections du sous-jeu 150 (images vides, détecteur int8 512, seuil 0,25 : ``rejet-ct150-brut.json``)
  classées « fond », imagette recadrée comme la chaîne (mountain.crop, marge 0,1), avec et sans vote miroir
  (moyenne des logits flottants de l'imagette et de son retournement).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime

from mountain.crop import crop
from mountain.paths import CLASSIFIER_MBV2_DIR
from mountain.preprocess import board_view

MISSOURI = Path("data/datasets/camera_traps/missouri")


def entree(pix):
    x = np.asarray(pix, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.round(x * 127.0) / 127.0   # grille de 7 bits, comme à l'entraînement


def logits(sess, x, miroir):
    z = sess.run(None, {"input": x})[0].reshape(-1)
    if miroir:
        z = (z + sess.run(None, {"input": x[..., ::-1].copy()})[0].reshape(-1)) / 2
    return z


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modele", required=True)
    ap.add_argument("--ref", default="alpes10_mobilenetv2_050_128_ema_mix_kd_terrain03_g0")
    ap.add_argument("--ct", type=Path, default=Path("artifacts/res/rejet-ct150-brut.json"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    m = json.loads((CLASSIFIER_MBV2_DIR / a.modele / "metrics.json").read_text(encoding="utf-8"))
    r = json.loads((CLASSIFIER_MBV2_DIR / a.ref / "metrics.json").read_text(encoding="utf-8"))
    c = np.array(m["test"]["confusion"])
    n = 10
    esp = c[:n]
    res = {"modele": a.modele, "ref": a.ref,
           "top1_10_especes": round(float(np.trace(c[:n, :n]) / esp.sum()), 4),
           "top1_10_especes_ref_torch": r["test"]["top1"], "top1_10_especes_ref_onnx": r["test"]["top1_onnx"],
           "imagettes_animaux_test": int(esp.sum()),
           "animaux_classes_fond": int(esp[:, n].sum()), "part_animaux_classes_fond": round(float(esp[:, n].sum() / esp.sum()), 4),
           "fond_test_rappel": round(float(c[n, n] / max(c[n].sum(), 1)), 4), "fond_test_effectif": int(c[n].sum()),
           "top1_10_especes_sans_fond_predit": round(float(np.trace(c[:n, :n]) / max(esp[:, :n].sum(), 1)), 4)}
    sess = onnxruntime.InferenceSession(str(CLASSIFIER_MBV2_DIR / a.modele / "model.onnx"), providers=["CPUExecutionProvider"])
    ct = json.loads(a.ct.read_text(encoding="utf-8"))
    fp = []
    for l in ct["lignes"]["0.25"]:
        if l["cotes_px"]:
            continue   # image avec animal
        dets = [d for d in l["resultats"] if d["classe"] == "animal"]
        if not dets:
            continue
        vue, _ = board_view(MISSOURI / l["image"], 512)
        for d in dets:
            k = crop(vue, d["boite"], 128, 0.1)
            if k is not None:
                fp.append(entree(k[0]))
    res["fausses_detections"] = len(fp)
    for nom, miroir in (("sans_miroir", False), ("miroir", True)):
        z = [logits(sess, x, miroir) for x in fp]
        res[f"fp_rejetees_{nom}"] = sum(int(v.argmax() == n) for v in z)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
