"""Jeu « inconnus » : animaux de Missouri Camera Traps hors des 10 espèces d'alpes10.

Sert à mesurer si le classifieur sait rejeter ce qu'il ne connaît pas (``scripts/classifier/rejet_inconnus.py``).

Entrée : ``data/datasets/camera_traps/missouri/frames.jsonl`` (une ligne par image entière, boîtes annotées ;
le jeu est téléchargé par ``make dataset-camera-traps``).
Sortie : ``data/datasets/camera_traps/inconnus/sources.csv`` (une ligne par boîte retenue) et ``LISEZMOI.md``
(provenance, licence, effectifs). Un fichier existant n'est jamais écrasé sans ``--ecraser``.

Retenu : chaque boîte dont la catégorie Missouri n'est pas l'une des 6 espèces communes à alpes10
(``CORRESPONDANCE`` de ``sous_jeu_nuit_jour.py``), dont le plus petit côté est d'au moins 24 px (REQ-033, comme
le jeu de jour et de nuit). Les images vides sont écartées.

Limite : Missouri ne contient ni humain ni véhicule ; le jeu ne couvre que les espèces hors liste.

Licence : CDLA-Permissive-1.0 (Missouri Camera Traps, LILA), la même que le jeu jour/nuit.

Reproduire : ``.venv/Scripts/python.exe scripts/classifier/jeu_inconnus.py``
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mountain import paths  # noqa: E402
from sous_jeu_nuit_jour import CORRESPONDANCE, TAILLE_MIN_BOITE, fraction_grise  # noqa: E402

CAMERA_TRAPS = paths.DATASETS / "camera_traps"
SOURCE = CAMERA_TRAPS / "missouri"
SORTIE = CAMERA_TRAPS / "inconnus"
LICENCE = "CDLA-Permissive-1.0"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ecraser", action="store_true", help="remplace sources.csv s'il existe")
    args = ap.parse_args()

    if (SORTIE / "sources.csv").exists() and not args.ecraser:
        print(f"{SORTIE / 'sources.csv'} existe déjà (utiliser --ecraser pour le refaire)")
        return 0

    classes = json.loads((paths.CLASSIFIER_MBV2_DIR / "alpes10_mobilenetv2_050_128_ema_mix_kd_terrain03_g0"
                          / "classes.json").read_text(encoding="utf-8"))
    # Garde-fou : aucune catégorie retenue ne doit porter le nom d'une des 10 classes.
    lignes, ecartees, gris_par_image = [], Counter(), {}
    categories = Counter()
    with open(SOURCE / "frames.jsonl", encoding="utf-8") as f:
        for ligne in f:
            d = json.loads(ligne)
            cat = d["categorie"]
            if cat == "empty" or not d["boites"]:
                continue
            if cat in CORRESPONDANCE:
                continue
            if cat in classes:
                raise SystemExit(f"catégorie {cat} présente dans les 10 classes : revoir la correspondance")
            chemin = SOURCE / d["image_entiere"]
            if not chemin.is_file():
                ecartees["image absente"] += 1
                continue
            if d["image_entiere"] not in gris_par_image:
                gris_par_image[d["image_entiere"]] = fraction_grise(chemin, 3)
            for x1, y1, x2, y2 in d["boites"]:
                if min(x2 - x1, y2 - y1) < TAILLE_MIN_BOITE:
                    ecartees["boîte < 24 px"] += 1
                    continue
                categories[cat] += 1
                lignes.append({
                    "fichier": f"missouri/{d['image_entiere']}",
                    "espece": cat,            # hors liste : pas de classe alpes10
                    "categorie_missouri": cat,
                    "condition": "nuit" if gris_par_image[d["image_entiere"]] >= 0.995 else "jour",
                    "sequence": Path(d["image_entiere"]).parent.name,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "fraction_grise": round(gris_par_image[d["image_entiere"]], 4),
                    "licence": d["licence"],
                    "source": d["source"],
                })

    SORTIE.mkdir(parents=True, exist_ok=True)
    champs = ["fichier", "espece", "categorie_missouri", "condition", "sequence", "x1", "y1", "x2", "y2",
              "fraction_grise", "licence", "source"]
    with open(SORTIE / "sources.csv", "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=champs)
        ecrivain.writeheader()
        ecrivain.writerows(lignes)

    nuit = sum(1 for l in lignes if l["condition"] == "nuit")
    detail = "\n".join(f"| {c} | {n} |" for c, n in categories.most_common())
    (SORTIE / "LISEZMOI.md").write_text(
        f"# Jeu « inconnus » (espèces hors liste d'alpes10)\n\n"
        f"- Source : Missouri Camera Traps (LILA), dossier `missouri/` de ce jeu, images entières annotées par boîte.\n"
        f"- Licence : **{LICENCE}** (vérifiée dans `frames.jsonl`, champ `licence`).\n"
        f"- Retenu : catégories hors des 6 espèces communes à alpes10, boîte ≥ {TAILLE_MIN_BOITE} px.\n"
        f"- Effectif : {len(lignes)} imagettes, dont {nuit} de nuit / IR (seuil de gris du jeu jour/nuit).\n"
        f"- Écartées : {dict(ecartees) or 'aucune'}.\n"
        f"- Pas d'humain ni de véhicule dans cette source.\n\n"
        f"| Catégorie Missouri | Imagettes |\n|---|---|\n{detail}\n",
        encoding="utf-8")
    print(f"{len(lignes)} imagettes inconnues ({nuit} de nuit), {len(categories)} catégories -> {SORTIE}")
    print(f"écartées : {dict(ecartees)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
