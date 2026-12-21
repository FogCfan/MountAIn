"""Seuil sur P(fond) du classifieur 11 classes (PC, flottant, sans entraînement).

Rejet si P(fond) >= t, probabilités = softmax de la moyenne des logits (imagette + miroir). Pour chaque t :
fausses détections rejetées (sous-jeu 150), part des vrais animaux du test rejetés, top-1 des 10 espèces parmi les
non rejetés (argmax restreint aux 10 espèces).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import train_mobilenetv2 as T
from eval_fond11 import MISSOURI, entree, logits
from mountain import config, paths
from mountain.crop import crop
from mountain.preprocess import board_view, classifier_crop_input

SEUILS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def fausses_detections(ct):
    """Entrées (1, 3, 128, 128) des détections sur images vides du sous-jeu 150 (seuil 0,25)."""
    ct = json.loads(ct.read_text(encoding="utf-8"))
    fp = []
    for l in ct["lignes"]["0.25"]:
        if l["cotes_px"]:
            continue
        dets = [d for d in l["resultats"] if d["classe"] == "animal"]
        if not dets:
            continue
        vue, _ = board_view(MISSOURI / l["image"], 512)
        for d in dets:
            k = crop(vue, d["boite"], 128, 0.1)
            if k is not None:
                fp.append(entree(k[0]))
    return fp


def int8(a):
    """Critère entier : marge = code(fond) - max(codes des 10 espèces) >= m, codes = demi-somme avec le miroir."""
    d = np.load(a.int8)
    t, vrai, ex, ech = d["test"].astype(int), d["vrai"], d["extras"].astype(int), float(d["echelle"])
    n = t.shape[1] - 1
    marge = lambda c: c[:, n] - c[:, :n].max(1)
    mt, me = marge(t), marge(ex)
    pred = t[:, :n].argmax(1)
    res = {"echelle": ech, "animaux_test": len(vrai), "fausses_detections": len(ex),
           "top1_10_especes_sans_rejet": round(float((pred == vrai).mean()), 4),
           "marge_fausses_detections": sorted(int(v) for v in me), "marges": []}
    # point flottant de référence : P(fond) >= 0,15, soit à peu près les mêmes comptes (7/10, 2,4 %)
    for m in range(-30, 7, 2):
        g = mt < m
        res["marges"].append({"m": m, "fp_rejetees": int((me >= m).sum()), "animaux_rejetes": int((~g).sum()),
                              "part_animaux_rejetes": round(float((~g).mean()), 4),
                              "top1_non_rejetes": round(float((pred[g] == vrai[g]).mean()), 4)})
    sortie = a.out or Path("artifacts/res/fond11-int8-marge.json")
    sortie.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in res["marges"]:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modele", default="alpes10_mobilenetv2_050_128_ema_mix_kd_terrain03_fond11_g0")
    ap.add_argument("--ct", type=Path, default=Path("artifacts/res/rejet-ct150-brut.json"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--prep-extras", type=Path, metavar="NPZ",
                    help="écrit les imagettes des fausses détections (entrée x) pour sdk_export_classifier.py --extras, puis s'arrête")
    ap.add_argument("--int8", type=Path, metavar="CODES_NPZ",
                    help="mode int8 : codes_miroir.npz de l'export (test + fausses détections), critère de marge en codes")
    a = ap.parse_args()
    if a.int8:
        return int8(a)
    cfg = yaml.safe_load(paths.CLASSIFIER_MBV2_CONFIG.read_text(encoding="utf-8"))
    _, especes = config.species_list(cfg)
    especes = list(especes)
    n = len(especes)
    test = T.lire_sources(paths.INAT_DATASETS / cfg["dataset"]["name"], especes, 0.0)["test"]
    sess = onnxruntime.InferenceSession(str(paths.CLASSIFIER_MBV2_DIR / a.modele / "model.onnx"),
                                        providers=["CPUExecutionProvider"])
    pf, pred, vrai = [], [], []
    for chemin, boite, k in test:
        x = classifier_crop_input(chemin, boite, 128, cfg["crop_margin"])
        z = logits(sess, x, True)
        pf.append(softmax(z)[n]); pred.append(int(z[:n].argmax())); vrai.append(k)
    pf, pred, vrai = map(np.array, (pf, pred, vrai))
    fp = fausses_detections(a.ct)
    if a.prep_extras:
        np.savez(a.prep_extras, x=np.stack([x[0] for x in fp]))
        print(len(fp), "imagettes ->", a.prep_extras)
        return
    fp = np.array([softmax(logits(sess, x, True))[n] for x in fp])
    a.out = a.out or Path("artifacts/res/fond11-seuil-pfond.json")
    _unused = []
    res = {"modele": a.modele, "animaux_test": len(vrai), "fausses_detections": len(fp),
           "top1_sans_rejet_10_logits": round(float((pred == vrai).mean()), 4),
           "pfond_fausses_detections": [round(float(v), 3) for v in sorted(fp)], "seuils": []}
    for t in SEUILS:
        garde = pf < t
        res["seuils"].append({"t": t, "fp_rejetees": int((fp >= t).sum()),
                              "animaux_rejetes": int((~garde).sum()), "part_animaux_rejetes": round(float((~garde).mean()), 4),
                              "top1_non_rejetes": round(float((pred[garde] == vrai[garde]).mean()), 4)})
    print(json.dumps(res, indent=1, ensure_ascii=False))
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
