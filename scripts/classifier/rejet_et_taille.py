"""Le rejet du fond frappe-t-il la taille ou l'espèce inconnue ? (PC, référence TOSA fond12, miroir)

1. Hors domaine : taux de rejet des vrais animaux de Missouri (cache de ``seuil_et_rejet.py``) par côté de boîte,
   et selon que l'espèce est connue de fond12 ou non.
2. Dans le domaine : images du jeu de test iNat (boîte du détecteur sur l'image d'origine, faute de vérité), réduites
   pour que le côté (min largeur/hauteur) de la boîte fasse ~32, 64, 128 px dans la vue 512 (``board_view`` à
   ``512 f``, centrée sur un fond en miroir pour garder 512 × 512), puis recadrage et classes comme la chaîne.
3. Marge selon la taille : images vides signalées de Missouri et rejet à 32 px selon les marges.
Usage : python scripts/classifier/rejet_et_taille.py [--out artifacts/res/rejet-et-taille.json]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

racine = Path(__file__).parents[2]
sys.path.insert(0, str(racine / "src"))
sys.path.insert(0, str(racine / "scripts" / "npu"))
sys.path.insert(0, str(racine / "scripts" / "classifier"))
from eval_chaine_rejet import codes_boite  # noqa: E402
from sdk_eval_chain import ModeleTosa  # noqa: E402

from mountain import chain  # noqa: E402
from mountain.preprocess import board_view  # noqa: E402
from mountain.yolov10_decode import iou  # noqa: E402

TRANCHES = [("< 48", 0, 48), ("48-96", 48, 96), ("96-192", 96, 192), ("> 192", 192, 1e9)]
CONNUES = {"red_deer", "wild_boar", "roe_deer", "european_hare", "red_fox", "red_squirrel"}
MARGES = (-24, -16, -8, 0, 8, 16)
TAILLES = (None, 128, 64, 32)
CLASSIFIEUR = racine / "exports/npu/fond12-2026-12-16-he"
DATASET = racine / "data/datasets/inat/faune"
_M = {}


def diff(logits):
    return logits[-1] - max(logits[:-1])


def cote(b):
    return min(b[2] - b[0], b[3] - b[1])


def tranche(c):
    return next(n for n, lo, hi in TRANCHES if lo <= c < hi)


def part1():
    r = json.loads((racine / "artifacts/res/seuil-rejet-ct1006-0.25.json").read_text(encoding="utf-8"))
    frames = {e["image_entiere"]: e for e in (json.loads(x) for x in (
        racine / "data/datasets/camera_traps/missouri/frames.jsonl").read_text(encoding="utf-8").splitlines())}
    from mountain.preprocess import board_box
    out = {}
    for l in r["lignes"]["0.25"]:
        e = frames[l["image"]]
        for b, c in zip(e["boites"], l["cotes_px"]):
            ref = board_box(b, e["largeur"], e["hauteur"], r["taille"], r["largeur"])
            animaux = [d for d in l["resultats"] if d["classe"] == chain.ANIMAL]
            m = max(animaux, key=lambda d: iou(d["boite"], ref), default=None)
            if m is None or iou(m["boite"], ref) < chain.IOU_RETROUVE or not m.get("logits"):
                continue
            k = ("connue" if l["categorie"] in CONNUES else "inconnue")
            for cle in (tranche(c), "tout"):
                for kk in (k, "toutes"):
                    s = out.setdefault(cle, {}).setdefault(kk, {"n": 0, **{f"rej{m_}": 0 for m_ in MARGES}})
                    s["n"] += 1
                    for m_ in MARGES:
                        s[f"rej{m_}"] += diff(m["logits"]) >= m_
    return out


def vides_marge_taille(regle):
    """Images vides de Missouri signalées si la marge dépend du côté de la boîte détectée (regle(cote) -> marge)."""
    r = json.loads((racine / "artifacts/res/seuil-rejet-ct1006-0.25.json").read_text(encoding="utf-8"))
    vides = signalees = 0
    for l in r["lignes"]["0.25"]:
        gardes = [d for d in l["resultats"] if d["classe"] == chain.ANIMAL and not (
            d.get("logits") and diff(d["logits"]) >= regle(cote(d["boite"])))]
        if not l["cotes_px"]:
            vides += 1
            signalees += bool(gardes)
    return signalees, vides


def _init():
    _M["m"] = ModeleTosa(CLASSIFIEUR)
    _M["c"] = _M["m"].io["params"]["classes"]


def _image(arg):
    e, tailles = arg
    modele = _M["m"]
    res = {}
    chemin = DATASET / e["image_entiere"]
    for t in tailles:
        if t is None:
            vue, b = board_view(chemin, 512, e["boite_entiere"])
        else:
            _, b0 = board_view(chemin, 512, e["boite_entiere"])
            if b0 is None or cote(b0) < t:
                continue
            taille = max(8, round(512 * t / cote(b0)))
            petite, b = board_view(chemin, taille, e["boite_entiere"])
            if b is None:
                continue
            p = (512 - taille) // 2
            vue = np.pad(petite, ((p, 512 - taille - p), (p, 512 - taille - p), (0, 0)), mode="symmetric")
            b = [x + p for x in b]
        if b is None:
            continue
        c = codes_boite(modele, vue, b, 0.1)
        if c is None:
            continue
        res["natif" if t is None else str(t)] = {"cote": round(float(cote(b)), 1), "codes": c.tolist()}
    return e["espece"], res


def part2(jobs):
    frames = [json.loads(x) for x in (DATASET / "frames_test.jsonl").read_text(encoding="utf-8").splitlines()]
    with Pool(jobs, initializer=_init) as p:
        rs = p.map(_image, [(e, TAILLES) for e in frames], chunksize=4)
    classes = ModeleTosa(CLASSIFIEUR).io["params"]["classes"]
    out = {}
    for cle in ["natif", "128", "64", "32"]:
        lignes = [(esp, r[cle]["codes"]) for esp, r in rs if cle in r]
        s = {"n": len(lignes), "cote_moyen": round(float(np.mean([r[cle]["cote"] for _, r in rs if cle in r])), 1)}
        top_tous = sum(classes[int(np.argmax(c[:-1]))] == esp for esp, c in lignes)
        s["top1_toutes"] = top_tous
        for m in MARGES:
            gardees = [(esp, c) for esp, c in lignes if c[-1] - max(c[:-1]) < m]
            s[f"rej{m}"] = len(lignes) - len(gardees)
            s[f"top1_gardees{m}"] = sum(classes[int(np.argmax(c[:-1]))] == esp for esp, c in gardees)
            s[f"n_gardees{m}"] = len(gardees)
        out[cle] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("artifacts/res/rejet-et-taille.json"))
    a = ap.parse_args()
    res = {"hors_domaine": part1(), "dans_le_domaine": part2(a.jobs), "vides_missouri": {}}
    for nom, regle in {"-8 partout": lambda c: -8, "-8 / -16 sous 48": lambda c: -8 if c >= 48 else -16,
                       "-8 / -24 sous 48": lambda c: -8 if c >= 48 else -24, "-8 / 0 sous 48": lambda c: -8 if c >= 48 else 0,
                       "-8 / +8 sous 48": lambda c: -8 if c >= 48 else 8, "-8 / +16 sous 48": lambda c: -8 if c >= 48 else 16,
                       "aucun rejet": lambda c: 1e9}.items():
        sg, v = vides_marge_taille(regle)
        res["vides_missouri"][nom] = f"{sg}/{v}"
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
