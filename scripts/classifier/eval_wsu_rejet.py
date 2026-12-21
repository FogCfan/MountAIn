"""Rejet du fond sur WSU Lynx (PC : détecteur flottant 512, classifieur fond11 int8 TOSA).

Entrée : sortie de ``eval_camera_traps.py --pt … --classifier <fond11> --miroir`` sur le sous-ensemble WSU Lynx.
Rejet d'une boîte « animal » si ``code(fond) - max(codes espèces) >= m`` (codes avec miroir). Vides : images
signalées « animal » avant et après ; images avec animal : images/boîtes dont l'animal détecté est perdu.
"""
import argparse
import json
import math
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--brut", type=Path, default=Path("artifacts/res/wsu-lynx-fond11-brut.json"))
    ap.add_argument("--m", type=int, nargs="+", default=[-32, -24, -16, -8, 0])
    ap.add_argument("--liste", type=Path, help="JSON à clé « images » : ne garde que ces images (sites tenus à l'écart)")
    ap.add_argument("--tout-vide", action="store_true", help="toutes les images sont des vides (Missouri 229)")
    ap.add_argument("--out", type=Path, default=Path("artifacts/res/wsu-lynx-fond11-rejet.json"))
    a = ap.parse_args()
    lignes = json.loads(a.brut.read_text(encoding="utf-8"))["lignes"]["0.25"]
    if a.liste:
        garder = {x.replace("\\", "/") for x in json.loads(a.liste.read_text(encoding="utf-8"))["images"]}
        lignes = [l for l in lignes if l["image"].replace("\\", "/") in garder]
    res = {}
    vide = (lambda l: True) if a.tout_vide else (lambda l: l["categorie"] == "empty")
    for nom, filtre in (("vides", vide), ("animaux", lambda l: not vide(l))):
        sel = [l for l in lignes if filtre(l)]
        an = lambda l: [d for d in l["resultats"] if d["classe"] == "animal"]
        sans = sum(bool(an(l)) for l in sel)
        boites = sum(len(an(l)) for l in sel)
        s = {"images": len(sel), "images_avec_animal_detecte_sans_rejet": sans, "boites_animal": boites, "par_m": {}}
        for m in a.m:
            rej = lambda d: bool(d.get("logits")) and d["logits"][-1] - max(d["logits"][:-1]) >= m
            gardees = sum(any(not rej(d) for d in an(l)) for l in sel)
            br = sum(rej(d) for l in sel for d in an(l))
            s["par_m"][str(m)] = {"images_signalees": gardees, "ic95_pct": wilson(gardees, len(sel)), "boites_rejetees": br,
                                  "images_animal_perdues": sans - gardees, "pct_boites_rejetees": round(100 * br / max(boites, 1), 1)}
        if nom == "animaux":
            for esp in sorted({l["categorie"] for l in sel}):
                ss = [l for l in sel if l["categorie"] == esp]
                s.setdefault("par_espece", {})[esp] = {"images": len(ss), "detectees": sum(bool(an(l)) for l in ss),
                    **{f"perdues_m{m}": sum(bool(an(l)) and all(bool(d.get("logits")) and d["logits"][-1] - max(d["logits"][:-1]) >= m for d in an(l)) for l in ss) for m in a.m}}
        res[nom] = s
    print(json.dumps(res, indent=1, ensure_ascii=False))
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
