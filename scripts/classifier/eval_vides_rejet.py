"""Images vides signalées « animal » sans et avec rejet du fond (PC, TOSA int8).

Entrée : sortie de ``eval_camera_traps.py --classifier <fond11> --miroir`` (codes à 11 classes, demi-somme avec le
miroir). Rejet si ``code(fond) - max(codes espèces) >= m``. Distingue les images du sous-jeu 150 (qui ont servi à
régler m) des autres (jamais utilisées pour un réglage).
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--brut", type=Path, default=Path("artifacts/res/vides229-fond11-brut.json"))
    ap.add_argument("--sous-jeu", type=Path, default=Path("artifacts/res/sous_jeu_150.json"))
    ap.add_argument("--m", type=int, nargs="+", default=[-24, -20, -16, -12, -8])
    ap.add_argument("--out", type=Path, default=Path("artifacts/res/vides229-fond11-rejet.json"))
    a = ap.parse_args()
    lignes = json.loads(a.brut.read_text(encoding="utf-8"))["lignes"]["0.25"]
    reglage = {p.replace("/", "\\") for p in json.loads(a.sous_jeu.read_text(encoding="utf-8"))["images"]}
    res = {}
    for nom, filtre in (("toutes_229", lambda r: True), ("independantes_180", lambda r: r not in reglage)):
        sel = [l for l in lignes if filtre(l["image"].split("missouri\\")[-1].replace("/", "\\"))]
        boites = [d for l in sel for d in l["resultats"] if d["classe"] == "animal" and d.get("logits")]
        sortie = {"images": len(sel), "images_signalees_sans_rejet": sum(any(d["classe"] == "animal" for d in l["resultats"]) for l in sel),
                  "boites_animal": len(boites), "par_m": {}}
        for m in a.m:
            rej = lambda d: d["logits"][-1] - max(d["logits"][:-1]) >= m
            sortie["par_m"][str(m)] = {
                "boites_rejetees": sum(rej(d) for d in boites),
                "images_signalees": sum(any(d["classe"] == "animal" and (not d.get("logits") or not rej(d)) for d in l["resultats"]) for l in sel)}
        res[nom] = sortie
    print(json.dumps(res, indent=1, ensure_ascii=False))
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
