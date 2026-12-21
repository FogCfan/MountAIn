"""Sous-jeux jour / nuit (IR) de Missouri Camera Traps pour les 10 classes d'alpes10.

Entrée : ``data/datasets/camera_traps/missouri/frames.jsonl`` (une ligne par image entière, boîtes annotées).
Sortie : ``data/datasets/camera_traps/alpes_nuit_jour/sources.csv`` (une ligne par animal retenu), et ``LISEZMOI.md``
avec la licence et les effectifs. Le dossier de sortie est créé ; un fichier existant n'est jamais écrasé sans
``--ecraser``.

Correspondance exacte des espèces (pas de rapprochement approximatif) :
  red_deer -> cerf, roe_deer -> chevreuil, red_squirrel -> ecureuil, red_fox -> renard,
  european_hare -> lievre, wild_boar -> sanglier.
  Écartées : white_tailed_deer (cerf de Virginie, autre espèce que le cerf élaphe), mouflon, et toutes les espèces
  absentes de alpes10.

Condition d'image, lue sur les pixels : une image infrarouge (IR) est en niveaux de gris, donc R≈G≈B. Une image
est « nuit » si au moins ``--seuil-nuit`` des pixels échantillonnés ont un écart max entre canaux ≤ ``--tolerance``
(IR) ; « jour » si la fraction est ≤ ``--seuil-jour``. Entre les deux : écartée (ambiguë).

Recadrage : pas fait ici. La boîte est gardée en pixels d'origine ; l'évaluation passe par
``mountain.preprocess.classifier_crop_input``, le même recadrage que la chaîne (marge ``crop_margin``).

Reproduire : ``.venv/Scripts/python.exe scripts/classifier/sous_jeu_nuit_jour.py``
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mountain import paths  # noqa: E402

CAMERA_TRAPS = paths.DATASETS / "camera_traps"
SOURCE = CAMERA_TRAPS / "missouri"
SORTIE = CAMERA_TRAPS / "alpes_nuit_jour"

# categorie Missouri -> classe alpes10 (correspondance exacte d'espèce)
CORRESPONDANCE = {
    "red_deer": "cerf",
    "roe_deer": "chevreuil",
    "red_squirrel": "ecureuil",
    "red_fox": "renard",
    "european_hare": "lievre",
    "wild_boar": "sanglier",
}
TAILLE_MIN_BOITE = 24  # px : REQ-033, taille apparente minimale détectable


def fraction_grise(chemin: Path, tolerance: int, pas: int = 4) -> float:
    """Part des pixels (échantillonnés tous les ``pas``) dont les trois canaux diffèrent d'au plus ``tolerance``."""
    with Image.open(chemin) as img:
        rgb = np.asarray(img.convert("RGB"))[::pas, ::pas].astype(np.int16)
    ecart = np.maximum.reduce([np.abs(rgb[..., 0] - rgb[..., 1]), np.abs(rgb[..., 1] - rgb[..., 2]),
                               np.abs(rgb[..., 0] - rgb[..., 2])])
    return float((ecart <= tolerance).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tolerance", type=int, default=3, help="écart max entre canaux pour « gris » (défaut : 3)")
    ap.add_argument("--seuil-nuit", type=float, default=0.97, help="fraction grise minimale pour « nuit » (défaut : 0,97)")
    ap.add_argument("--seuil-jour", type=float, default=0.60, help="fraction grise maximale pour « jour » (défaut : 0,60)")
    ap.add_argument("--ecraser", action="store_true", help="remplace un dossier de sortie existant")
    ap.add_argument("--sortie", type=Path, default=SORTIE)
    args = ap.parse_args()

    if args.sortie.exists() and not args.ecraser:
        print(f"{args.sortie} existe déjà : relancer avec --ecraser ou --sortie autre", file=sys.stderr)
        return 2

    cadres = [json.loads(l) for l in (SOURCE / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cadres.sort(key=lambda d: d["image_entiere"])
    lignes, ecartees = [], Counter()
    gris_par_image = {}
    for d in cadres:
        if d["categorie"] not in CORRESPONDANCE:
            continue
        chemin = SOURCE / d["image_entiere"]
        if not chemin.is_file():
            ecartees["image absente"] += 1
            continue
        if d["image_entiere"] not in gris_par_image:
            gris_par_image[d["image_entiere"]] = fraction_grise(chemin, args.tolerance)
        frac = gris_par_image[d["image_entiere"]]
        if frac >= args.seuil_nuit:
            condition = "nuit"
        elif frac <= args.seuil_jour:
            condition = "jour"
        else:
            ecartees["image ambiguë (gris partiel)"] += 1
            continue
        sequence = Path(d["image_entiere"]).parent.name
        for x1, y1, x2, y2 in d["boites"]:
            if min(x2 - x1, y2 - y1) < TAILLE_MIN_BOITE:
                ecartees["boîte trop petite"] += 1
                continue
            lignes.append({
                "fichier": f"missouri/{d['image_entiere']}", "espece": CORRESPONDANCE[d["categorie"]],
                "categorie_missouri": d["categorie"], "condition": condition, "sequence": sequence,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2, "fraction_grise": round(frac, 4),
                "licence": d["licence"], "source": d["source"],
            })

    args.sortie.mkdir(parents=True, exist_ok=True)
    with open(args.sortie / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)

    effectifs = Counter((l["condition"], l["espece"]) for l in lignes)
    especes = sorted(set(CORRESPONDANCE.values()))
    lisez = [
        "# Sous-jeux jour / nuit (IR) pour alpes10 — Missouri Camera Traps",
        "",
        "Licence : CDLA-Permissive-1.0 (Missouri Camera Traps, LILA BC ; citer Zhang et al., 2016).",
        "Généré par `scripts/classifier/sous_jeu_nuit_jour.py` "
        f"(tolérance {args.tolerance}, seuil nuit {args.seuil_nuit}, seuil jour {args.seuil_jour}).",
        "Un animal = une boîte annotée d'une image entière ; plusieurs images d'une même séquence sont "
        "très semblables : le nombre effectif d'animaux indépendants est inférieur.",
        "",
        "| Espèce | Jour | Nuit |",
        "|---|---|---|",
    ]
    lisez += [f"| {e} | {effectifs[('jour', e)]} | {effectifs[('nuit', e)]} |" for e in especes]
    lisez += [f"| **total** | {sum(effectifs[('jour', e)] for e in especes)} | "
              f"{sum(effectifs[('nuit', e)] for e in especes)} |", ""]
    if ecartees:
        lisez.append("Écartés : " + ", ".join(f"{k} : {v}" for k, v in ecartees.items()) + ".")
    (args.sortie / "LISEZMOI.md").write_text("\n".join(lisez) + "\n", encoding="utf-8")

    print(f"{len(lignes)} animaux : jour {sum(effectifs[('jour', e)] for e in especes)}, "
          f"nuit {sum(effectifs[('nuit', e)] for e in especes)} ; écartés {dict(ecartees)}")
    print(f"images : {sum(1 for v in gris_par_image.values() if v >= args.seuil_nuit)} nuit, "
          f"{sum(1 for v in gris_par_image.values() if v <= args.seuil_jour)} jour")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
