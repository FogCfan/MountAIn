"""Ventile les résultats d'un banc (chaîne ou pièges photo) entre images « nuit/IR » et « jour » (J3, robustesse).

Heuristique (lue sur les pixels, sans modèle) : une image infrarouge est en niveaux de gris, donc R≈G≈B. On échantillonne
un pixel sur 4 ; la « fraction grise » est la part des pixels dont les trois canaux diffèrent d'au plus ``--tolerance``
(3 par défaut). Image « nuit/IR » si cette fraction ≥ ``--seuil`` (0,97 par défaut, comme
``scripts/classifier/sous_jeu_nuit_jour.py``), sinon « jour ». La luminance moyenne est relevée mais ne décide pas : une
image en niveaux de gris prise de jour (rare) serait classée nuit, une image couleur sombre serait classée jour.

Lecture seule : aucun fichier modifié hors ``--planche``.
    python scripts/bench/ventiler_nuit.py banc --chain artifacts/banc/.../chain.json --dataset data/datasets/inat/faune
    python scripts/bench/ventiler_nuit.py ct --res artifacts/res/ct150-sq512.json --planche captures/nuit-ir.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def mesurer(chemin: Path, tolerance: int, pas: int = 4) -> tuple[float, float]:
    """(fraction grise, luminance moyenne 0-255) de l'image."""
    with Image.open(chemin) as img:
        rgb = np.asarray(img.convert("RGB"))[::pas, ::pas].astype(np.int16)
    ecart = np.maximum.reduce([np.abs(rgb[..., 0] - rgb[..., 1]), np.abs(rgb[..., 1] - rgb[..., 2]),
                               np.abs(rgb[..., 0] - rgb[..., 2])])
    return float((ecart <= tolerance).mean()), float(rgb.mean())


def classe(frac: float, seuil: float) -> str:
    return "nuit" if frac >= seuil else "jour"


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f} % ({a}/{b})" if b else "–"


def planche(chemins: list[Path], sortie: Path, n: int = 16) -> None:
    pas = max(1, len(chemins) // n)
    choix = chemins[::pas][:n]
    t = 300
    feuille = Image.new("RGB", (4 * t, 4 * (t * 9 // 16 + 14)), "white")
    for i, c in enumerate(choix):
        with Image.open(c) as im:
            im = im.convert("RGB")
            im.thumbnail((t, t * 9 // 16))
            x, y = (i % 4) * t, (i // 4) * (t * 9 // 16 + 14)
            feuille.paste(im, (x, y))
            ImageDraw.Draw(feuille).text((x + 2, y + t * 9 // 16 + 1), c.parent.name[:20] + "/" + c.name[-18:], fill="black")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    feuille.save(sortie)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["banc", "ct"])
    ap.add_argument("--chain", type=Path)
    ap.add_argument("--res", type=Path)
    ap.add_argument("--dataset", type=Path, default=Path("data/datasets/inat/faune"))
    ap.add_argument("--ct", type=Path, default=Path("data/datasets/camera_traps/missouri"))
    ap.add_argument("--seuil", type=float, default=0.97)
    ap.add_argument("--tolerance", type=int, default=3)
    ap.add_argument("--planche", type=Path)
    a = ap.parse_args()

    nuit_chemins: list[Path] = []
    groupes: dict[str, list] = {"jour": [], "nuit": []}
    lum: dict[str, list] = {"jour": [], "nuit": []}
    if a.mode == "banc":
        lignes = json.loads(a.chain.read_text(encoding="utf-8"))["lignes"]
        for l in lignes:
            ch = a.dataset / l["image"].replace("\\", "/")
            f, y = mesurer(ch, a.tolerance)
            c = classe(f, a.seuil)
            groupes[c].append(l); lum[c].append(y)
            if c == "nuit":
                nuit_chemins.append(ch)
        print(f"banc : {len(lignes)} images, seuil gris {a.seuil}, tolérance {a.tolerance}")
        for c in ("jour", "nuit"):
            g = groupes[c]
            retr = sum(1 for l in g if l["animaux"] > 0 and (l["iou"] or 0) >= 0.5)  # critère du bilan : IoU ≥ 0,5
            chaine = sum(1 for l in g if l["chaine"] == l["espece"])
            print(f"  {c:4}: {len(g)} images ; animal retrouvé {pct(retr, len(g))} ; chaîne {pct(chaine, len(g))} ; "
                  f"luminance moy. {np.mean(lum[c]) if g else 0:.0f}")
    else:
        res = json.loads(a.res.read_text(encoding="utf-8"))
        lignes = res["lignes"]["0.25"]
        print(f"ct : {len(lignes)} images, seuil {a.seuil}, seuil de confiance 0,25")
        for l in lignes:
            ch = a.ct / l["image"]
            f, y = mesurer(ch, a.tolerance)
            c = classe(f, a.seuil)
            groupes[c].append(l); lum[c].append(y)
            if c == "nuit":
                nuit_chemins.append(ch)
        for c in ("jour", "nuit"):
            g = groupes[c]
            vides = [l for l in g if not l["cotes_px"]]
            avec = [l for l in g if l["cotes_px"]]
            fausses = sum(1 for l in vides if l["animaux"] > 0)
            boites = [(co, r) for l in avec for co, r in zip(l["cotes_px"], l["retrouvees"])]
            pet = [(co, r) for co, r in boites if 24 <= co < 48]
            tout = sum(1 for _, r in boites if r is not None)
            r2448 = sum(1 for _, r in pet if r is not None)
            print(f"  {c:4}: {len(g)} images ({len(avec)} avec animal, {len(vides)} vides) ; "
                  f"boîtes retrouvées {pct(tout, len(boites))} ; 24–48 px {pct(r2448, len(pet))} ; "
                  f"vides signalées {pct(fausses, len(vides))} ; luminance moy. {np.mean(lum[c]) if g else 0:.0f}")
    if a.planche and nuit_chemins:
        planche(nuit_chemins, a.planche)
        print(f"planche : {a.planche} ({len(nuit_chemins)} images nuit/IR)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
