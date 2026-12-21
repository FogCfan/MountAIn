#!/usr/bin/env python3
# Récupère des images entières de l'ensemble de test, pour évaluer la chaîne détecteur + classifieur de bout en
# bout (scripts/npu/sdk_eval_chain.py).
#
# build_dataset_inat.py ne garde de chaque photo que le carré autour de l'animal ; ses images entières (frames/)
# viennent de l'ensemble d'entraînement et servent à calibrer le détecteur. Pour mesurer la chaîne sans biais, il
# faut des images entières que le classifieur n'a jamais vues : ce script retélécharge, pour chaque espèce,
# quelques photos de l'ensemble de test (adresses du journal), et note la boîte de l'animal trouvée par le même
# détecteur officiel, en flottant, à sa résolution d'origine — la boîte de référence.
#
# Sorties, dans data/datasets/inat/<name>/ (non versionné) :
#   frames_test/<espèce>/*.jpg   images entières
#   frames_test.jsonl            une ligne par image : espèce, fichier, boîte, auteur, licence
# Reprise possible : une image déjà notée dans frames_test.jsonl n'est pas retéléchargée.
#
# Demande torch et ultralytics (machine avec GPU) :
#   python scripts/classifier/fetch_test_frames.py [--especes equipe5] [--per-class 60]
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from build_dataset_inat import LOT, meilleure_boite, telecharger

from mountain import config, paths


def main():
    ap = argparse.ArgumentParser(description="Images entières de l'ensemble de test, avec la boîte de référence")
    ap.add_argument("--config", type=Path, default=paths.CLASSIFIER_MBV2_CONFIG)
    ap.add_argument("--especes", help="liste d'espèces (défaut : dataset.species_list)")
    ap.add_argument("--per-class", type=int, default=60, help="images par espèce, au plus")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds = cfg["dataset"]
    _, especes = config.species_list(cfg, args.especes)
    dossier = paths.INAT_DATASETS / ds["name"]
    sortie = dossier / "frames_test.jsonl"
    deja = [json.loads(l) for l in sortie.read_text(encoding="utf-8").splitlines()] if sortie.exists() else []
    connues = {e["id_photo"] for e in deja}
    journal = [json.loads(l) for l in (dossier / "journal.jsonl").read_text(encoding="utf-8").splitlines()]

    from ultralytics import YOLO

    from mountain.yolov10 import poids_officiels

    detecteur = YOLO(str(poids_officiels()))
    det = ds["detector"]
    with open(sortie, "a", encoding="utf-8") as f, ThreadPoolExecutor(ds["workers"]) as pool:
        for espece in especes:
            gardees = sum(e["espece"] == espece for e in deja)
            # Photos de test de l'espèce, prises à intervalles réguliers dans l'ordre des fichiers
            test = sorted((e for e in journal if e.get("ensemble") == "test" and e["espece"] == espece
                           and e["id_photo"] not in connues), key=lambda e: e["fichier"])
            pas = max(1, len(test) // max(1, args.per_class - gardees))
            for debut in range(0, len(test[::pas]), LOT):
                lot = test[::pas][debut:debut + LOT]
                images = list(pool.map(lambda p: telecharger(p, ds["user_agent"]), lot))
                presentes = [(p, im) for p, im in zip(lot, images) if im is not None]
                resultats = detecteur.predict([im for _, im in presentes], imgsz=det["imgsz"], conf=det["conf"],
                                              verbose=False) if presentes else []
                for (p, img), resultat in zip(presentes, resultats):
                    boite = meilleure_boite(resultat)
                    if boite is None or gardees >= args.per_class:
                        continue   # photo retirée ou modifiée depuis la construction du jeu
                    fichier = Path("frames_test") / espece / Path(p["fichier"]).name
                    (dossier / fichier).parent.mkdir(parents=True, exist_ok=True)
                    img.save(dossier / fichier, quality=92)
                    entree = {"id_photo": p["id_photo"], "espece": espece, "image_entiere": str(fichier),
                              "boite_entiere": [round(v, 1) for v in boite[1]], "score": round(boite[0], 3),
                              "attribution": p["attribution"], "licence": p["licence"]}
                    f.write(json.dumps(entree, ensure_ascii=False) + "\n")
                    f.flush()
                    gardees += 1
            print(f"{espece} : {gardees} images entières de test", flush=True)


if __name__ == "__main__":
    main()
