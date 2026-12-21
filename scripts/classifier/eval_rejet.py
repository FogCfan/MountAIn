"""Rejet des fausses détections par un seuil sur la confiance du classifieur (jalon J3, PC seulement).

Deux populations, sans recalcul du banc :
- (a) les détections retrouvées du banc 586 (``chain.json``, codes int8 déjà moyennés avec le miroir) ;
- (b) les détections « animal » des images vides du sous-jeu 150 (``rejet-ct150-brut.json`` : sortie de
  ``eval_camera_traps.py --classifier … --miroir``).
Les vrais animaux rejetés deviennent « non classé » (comptés faux dans la chaîne).

Scores : probabilité max (softmax des codes × échelle de sortie) et marge top-1 − top-2 en codes int8.
Limite : la détection retrouvée du banc est identifiée par son espèce = ``chaine`` (la plus sûre si plusieurs).
"""
import argparse
import json
import math
from pathlib import Path

ECHELLE = 0.046357358739566056  # model_io.json du classifieur terrain03


def scores(codes):
    z = [c * ECHELLE for c in codes]
    m = max(z)
    e = [math.exp(v - m) for v in z]
    sc = sorted(codes, reverse=True)
    return {"prob": max(e) / sum(e), "marge": sc[0] - sc[1]}


def retrouvees_banc(chain):
    sortie = []
    for l in chain["lignes"]:
        if l.get("chaine") is None:
            sortie.append(None)
            continue
        c = [r for r in l["resultats"] if r.get("espece") == l["chaine"] and r.get("logits")]
        r = max(c, key=lambda r: r["score"]) if c else None
        sortie.append(None if r is None else (scores(r["logits"]), l["chaine"] == l["espece"]))
    return sortie


def fonds(ct):
    sortie, vides = [], 0
    for l in ct["lignes"]["0.25"]:
        if l["cotes_px"]:
            continue
        vides += 1
        det = [scores(r["logits"]) for r in l["resultats"] if r["classe"] == "animal" and r.get("logits")]
        sortie.append(det)
    return vides, sortie


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chain", type=Path, default=Path("artifacts/banc/exp-512-terrain03-f2dcb8f1/chain.json"))
    ap.add_argument("--ct", type=Path, default=Path("artifacts/res/rejet-ct150-brut.json"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/res/rejet-terrain03-512.json"))
    ap.add_argument("--perte-max", type=float, default=0.01, help="perte de chaîne tolérée (défaut 1 point)")
    a = ap.parse_args()
    banc = retrouvees_banc(json.loads(a.chain.read_text(encoding="utf-8")))
    n_img = len(banc)
    vides, bruit = fonds(json.loads(a.ct.read_text(encoding="utf-8")))
    n_fp = sum(len(d) for d in bruit)
    n_fp_img = sum(1 for d in bruit if d)
    juste0 = sum(1 for b in banc if b and b[1])
    trouve = [b for b in banc if b]
    grilles = {"prob": [0.0, 0.3, 0.33, 0.36, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
               "marge": [0, 2, 4, 5, 10, 15, 20, 30, 40, 50, 60, 80]}
    res = {"images_banc": n_img, "chaine_sans_rejet": round(juste0 / n_img, 4), "retrouves": len(trouve),
           "images_vides": vides, "fausses_detections": n_fp, "images_vides_avec_detection": n_fp_img, "scores": {}}
    for nom, grille in grilles.items():
        lignes = []
        for s in grille:
            gardees = [b for b in trouve if b[0][nom] >= s]
            perdus = len(trouve) - len(gardees)
            justes = sum(1 for b in gardees if b[1])
            fp_gardes = sum(1 for d in bruit for x in d if x[nom] >= s)
            fp_img = sum(1 for d in bruit if any(x[nom] >= s for x in d))
            lignes.append({"seuil": s, "fp_rejetees": round(1 - fp_gardes / n_fp, 4),
                           "images_vides_signalees": f"{fp_img}/{vides}",
                           "animaux_perdus": round(perdus / len(trouve), 4),
                           "chaine": round(justes / n_img, 4),
                           "delta_chaine_pts": round((justes - juste0) / n_img * 100, 2)})
        ok = [l for l in lignes if l["delta_chaine_pts"] >= -a.perte_max * 100]
        res["scores"][nom] = {"seuils": lignes, "retenu": max(ok, key=lambda l: l["fp_rejetees"]) if ok else None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for nom, v in res["scores"].items():
        print(nom)
        for l in v["seuils"]:
            print(" ", l)
        print(" retenu:", v["retenu"])
    print({k: res[k] for k in list(res)[:6]})


if __name__ == "__main__":
    main()
