#!/usr/bin/env python3
# Construit le jeu d'images du classifieur MobileNetV2 (configs/classifier_mobilenetv2.yaml, section dataset).
# Les images vont dans un réservoir commun à toutes les listes d'espèces : relancer avec une autre liste ne
# télécharge que les espèces qui manquent.
#
# Source : iNaturalist, observations de niveau « research » dont la photo est sous licence libre (CC0, CC BY,
# CC BY-SA). L'auteur et la licence de chaque image sont dans sources.csv : les licences CC BY et CC BY-SA
# imposent de les citer si une image est montrée (rapport, vidéo).
#
# Différences avec build_dataset.py, qui reste le constructeur du jeu du pipeline hôte :
#   * filtre de licence, et observations annotées « mort » ou « trace » écartées ;
#   * découpage par observateur : toutes les photos d'un même observateur vont dans le même ensemble
#     (train, val ou test). Deux photos du même animal ne peuvent donc pas se trouver de part et d'autre ;
#   * l'animal est localisé par le MegaDetector officiel (poids non modifiés), par Ultralytics sur le GPU ;
#   * les listes d'espèces viennent de la configuration, sans nombre de classes imposé ;
#   * reprise possible : le journal retient chaque photo déjà traitée, et rien n'est jamais effacé.
#
# Sorties, dans data/datasets/inat/<name>/ (non versionné) :
#   train/ val/ test/<espèce>/*.jpg   image carrée autour de l'animal, avec une marge de contexte
#   frames/<espèce>/*.jpg             quelques images entières, pour calibrer le détecteur
#   sources.csv                       ensemble, espèce, observation, auteur, licence, boîte dans l'image stockée
#   manifest.json                     effectifs, licences, réglages
#   planche.jpg                       échantillon par espèce, pour un contrôle visuel
#   journal.jsonl                     une ligne par photo traitée (gardée ou rejetée, avec le motif)
#
# Demande torch et ultralytics (machine avec GPU) :
#   python scripts/classifier/build_dataset_inat.py [--especes alpes10]
import argparse
import csv
import hashlib
import io
import json
import random
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from mountain import config, paths
from mountain.preprocess import square_crop_box

API = "https://api.inaturalist.org/v1"
LOT = 32            # photos par passe du détecteur
PAR_PAGE = 200      # maximum de l'API
# Annotations iNaturalist (attribut, valeur) : « Alive or Dead » = 17, dont Dead = 19 ;
# « Evidence of Presence » = 22, dont Organism = 24 (les autres valeurs : empreinte, crotte, os, poil…)
MORT = (17, 19)
INDICE_DE_PRESENCE, ORGANISME = 22, 24


def get(url, agent, tentatives=4):
    """Requête HTTP GET ; quelques nouvelles tentatives si le réseau coupe."""
    for i in range(tentatives):
        try:
            requete = urllib.request.Request(url, headers={"User-Agent": agent})
            with urllib.request.urlopen(requete, timeout=60) as reponse:
                return reponse.read()
        except OSError:
            if i == tentatives - 1:
                raise
            time.sleep(3 * (i + 1))


def identifiant_taxon(nom, agent):
    """Identifiant iNaturalist du taxon, par son nom scientifique exact (la recherche de l'API est approchée)."""
    params = {"q": nom, "per_page": 30}
    for t in json.loads(get(f"{API}/taxa?{urllib.parse.urlencode(params)}", agent))["results"]:
        if t["name"] == nom:
            return t["id"]
    raise LookupError(f"taxon introuvable : {nom}")


def ensemble_de(observateur, parts, graine):
    """train, val ou test, d'après l'identifiant de l'observateur seulement.

    Le tirage ne dépend ni de l'espèce ni de l'ordre de parcours : un observateur garde le même ensemble d'une
    exécution à l'autre et d'une liste d'espèces à l'autre.
    """
    h = hashlib.sha256(f"{graine}:{observateur}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    if u < parts["test"]:
        return "test"
    return "val" if u < parts["test"] + parts["val"] else "train"


def hors_sujet(obs):
    """Observation annotée comme animal mort, ou comme simple trace (empreinte, crotte, os) : la caméra de la
    carte ne verra que des animaux vivants. Sur les 200 premières observations de blaireau, 64 sont annotées
    « mort » et 21 sont des traces. Les observations sans annotation sont gardées."""
    annotations = {(a["controlled_attribute_id"], a["controlled_value_id"]) for a in obs.get("annotations", [])}
    return MORT in annotations or any(k == INDICE_DE_PRESENCE and v != ORGANISME for k, v in annotations)


def photos_du_taxon(id_taxon, ds):
    """Photos sous licence libre du taxon : observations par identifiant croissant, bornées par observateur."""
    licences = set(ds["licences"])
    par_observateur = Counter()
    photos, vues, dernier = [], 0, 0
    while vues < ds["max_observations"]:
        params = {"taxon_id": id_taxon, "photos": "true", "photo_license": ",".join(ds["licences"]),
                  "quality_grade": ds["quality_grade"], "per_page": PAR_PAGE, "order_by": "id", "order": "asc",
                  "id_above": dernier}
        resultats = json.loads(get(f"{API}/observations?{urllib.parse.urlencode(params)}", ds["user_agent"]))["results"]
        if not resultats:
            break
        for obs in resultats:
            dernier = obs["id"]
            observateur = obs["user"]["id"]
            if par_observateur[observateur] >= ds["max_per_observer"] or vues >= ds["max_observations"]:
                continue
            if ds["skip_dead_and_traces"] and hors_sujet(obs):
                continue
            # photo_license ne filtre que les observations : contrôler la licence de chaque photo
            libres = [p for p in obs["photos"] if p.get("license_code") in licences][:ds["photos_per_observation"]]
            if not libres:
                continue
            par_observateur[observateur] += 1
            vues += 1
            for p in libres:
                photos.append({"id_observation": obs["id"], "id_photo": p["id"], "observateur": observateur,
                               "licence": p["license_code"], "attribution": p.get("attribution", ""),
                               "url": p["url"].replace("/square.", "/medium.")})
        time.sleep(1.0)   # une requête par seconde au plus
    return photos


def telecharger(photo, agent):
    try:
        return Image.open(io.BytesIO(get(photo["url"], agent, tentatives=2))).convert("RGB")
    except Exception:   # image illisible ou retirée : la photo est simplement rejetée
        return None


def dhash(img):
    """Empreinte perceptuelle : deux copies de la même photo donnent la même valeur."""
    arr = np.asarray(img.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits(arr[:, 1:] > arr[:, :-1]).tobytes().hex()


def meilleure_boite(resultat):
    """Boîte « animal » (classe 0) la plus sûre de l'image, ou None."""
    boites = resultat.boxes
    garde = [(float(c), b.tolist()) for c, k, b in zip(boites.conf, boites.cls, boites.xyxy) if int(k) == 0]
    return max(garde, default=None)


def planche(dossier, especes, taille=96, par_espece=12, graine=0):
    """Mosaïque d'imagettes telles que le modèle les voit (carré de square_crop_box), une ligne par espèce."""
    lignes = list(csv.DictReader(open(dossier / "sources.csv", encoding="utf-8")))
    tirage = random.Random(graine)
    mosaique = Image.new("RGB", (par_espece * taille, len(especes) * taille))
    for y, espece in enumerate(especes):
        choix = [l for l in lignes if l["espece"] == espece]
        for x, l in enumerate(tirage.sample(choix, min(par_espece, len(choix)))):
            img = Image.open(dossier / l["fichier"])
            boite = tuple(float(l[k]) for k in ("x1", "y1", "x2", "y2"))
            carre = square_crop_box(boite, img.width, img.height)
            mosaique.paste(img.crop(tuple(round(v) for v in carre)).resize((taille, taille), Image.BILINEAR),
                           (x * taille, y * taille))
    mosaique.save(dossier / "planche.jpg", quality=85)


def main():
    ap = argparse.ArgumentParser(description="Jeu d'images iNaturalist sous licence libre, découpé par observateur")
    ap.add_argument("--config", type=Path, default=paths.CLASSIFIER_MBV2_CONFIG)
    ap.add_argument("--especes", help="liste d'espèces à télécharger (défaut : dataset.species_list)")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds = cfg["dataset"]
    _, especes = config.species_list(cfg, args.especes)
    dossier = paths.INAT_DATASETS / ds["name"]
    dossier.mkdir(parents=True, exist_ok=True)
    journal_chemin = dossier / "journal.jsonl"

    # Reprise : photos déjà traitées et empreintes déjà gardées
    journal = [json.loads(l) for l in journal_chemin.read_text(encoding="utf-8").splitlines()] if journal_chemin.exists() else []
    traitees = {e["id_photo"] for e in journal}
    empreintes = {e["dhash"] for e in journal if e.get("fichier")}
    gardees = Counter(e["espece"] for e in journal if e.get("fichier"))
    entieres = Counter(e["espece"] for e in journal if e.get("image_entiere"))
    print(f"{dossier} : {len(traitees)} photos déjà traitées, {sum(gardees.values())} gardées", flush=True)

    from ultralytics import YOLO

    from mountain.yolov10 import poids_officiels

    detecteur = YOLO(str(poids_officiels()))
    recadrage, det = ds["crop"], ds["detector"]

    with open(journal_chemin, "a", encoding="utf-8") as sortie_journal, ThreadPoolExecutor(ds["workers"]) as pool:
        for espece, nom in especes.items():
            if gardees[espece] >= ds["target_per_class"]:
                continue
            photos = [p for p in photos_du_taxon(identifiant_taxon(nom, ds["user_agent"]), ds)
                      if p["id_photo"] not in traitees]
            print(f"{espece} ({nom}) : {len(photos)} photos à traiter", flush=True)
            for debut in range(0, len(photos), LOT):
                if gardees[espece] >= ds["target_per_class"]:
                    break
                lot = photos[debut:debut + LOT]
                images = list(pool.map(lambda p: telecharger(p, ds["user_agent"]), lot))
                presentes = [(p, im) for p, im in zip(lot, images) if im is not None]
                resultats = detecteur.predict([im for _, im in presentes], imgsz=det["imgsz"], conf=det["conf"],
                                              verbose=False) if presentes else []
                trouvees = {p["id_photo"]: meilleure_boite(r) for (p, _), r in zip(presentes, resultats)}
                for p, img in zip(lot, images):
                    if gardees[espece] >= ds["target_per_class"]:
                        break   # quota atteint : les photos restantes ne sont pas notées comme traitées
                    entree = {**p, "espece": espece}
                    if img is None:
                        entree["rejet"] = "illisible"
                    elif trouvees[p["id_photo"]] is None:
                        entree["rejet"] = "aucun animal"
                    else:
                        score, (x1, y1, x2, y2) = trouvees[p["id_photo"]]
                        empreinte = dhash(img)
                        if min(x2 - x1, y2 - y1) < recadrage["min_box_px"]:
                            entree["rejet"] = "animal trop petit"
                        elif empreinte in empreintes:
                            entree["rejet"] = "doublon"
                        else:
                            # Image stockée : le carré de la boîte avec sa marge de contexte, réduit si besoin
                            gauche, haut, droite, _ = square_crop_box(
                                (x1, y1, x2, y2), img.width, img.height, recadrage["context"])
                            cote = max(1, round(droite - gauche))
                            gx, gy = min(round(gauche), img.width - cote), min(round(haut), img.height - cote)
                            stockee = img.crop((gx, gy, gx + cote, gy + cote))
                            echelle = min(1.0, recadrage["stored_size"] / cote)
                            if echelle < 1.0:
                                stockee = stockee.resize((recadrage["stored_size"],) * 2, Image.BILINEAR)
                            ensemble = ensemble_de(p["observateur"], ds["split"], ds["split"]["seed"])
                            fichier = Path(ensemble) / espece / f"{p['id_observation']}_{p['id_photo']}.jpg"
                            (dossier / fichier).parent.mkdir(parents=True, exist_ok=True)
                            stockee.save(dossier / fichier, quality=92)
                            empreintes.add(empreinte)
                            gardees[espece] += 1
                            entree.update(fichier=str(fichier), ensemble=ensemble, dhash=empreinte, score=round(score, 3),
                                          x1=round((x1 - gx) * echelle, 1), y1=round((y1 - gy) * echelle, 1),
                                          x2=round((x2 - gx) * echelle, 1), y2=round((y2 - gy) * echelle, 1))
                            if ensemble == "train" and entieres[espece] < ds["frames_per_class"]:
                                entiere = Path("frames") / espece / fichier.name
                                (dossier / entiere).parent.mkdir(parents=True, exist_ok=True)
                                img.save(dossier / entiere, quality=92)
                                entieres[espece] += 1
                                entree.update(image_entiere=str(entiere), boite_entiere=[round(v, 1) for v in (x1, y1, x2, y2)])
                    traitees.add(p["id_photo"])
                    journal.append(entree)
                    sortie_journal.write(json.dumps(entree, ensure_ascii=False) + "\n")
                sortie_journal.flush()
                if (debut // LOT) % 10 == 9:
                    print(f"  {espece} : {min(debut + LOT, len(photos))}/{len(photos)} photos, {gardees[espece]} gardées",
                          flush=True)
            print(f"{espece} : {gardees[espece]} imagettes", flush=True)

    # sources.csv et manifest.json, reconstruits depuis le journal entier
    lignes = sorted((e for e in journal if e.get("fichier")), key=lambda e: e["fichier"])
    champs = ["fichier", "ensemble", "espece", "id_observation", "id_photo", "observateur", "licence", "attribution",
              "url", "score", "x1", "y1", "x2", "y2"]
    with open(dossier / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs, extrasaction="ignore")
        w.writeheader()
        w.writerows(lignes)

    presentes_au_total = sorted({e["espece"] for e in lignes})   # toutes les espèces du réservoir, pas la seule liste
    observateurs = defaultdict(set)
    for e in lignes:
        observateurs[e["ensemble"]].add(e["observateur"])
    communs = sum(len(observateurs[a] & observateurs[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
    manifeste = {
        "nom": ds["name"],
        "imagettes": {espece: dict(Counter(e["ensemble"] for e in lignes if e["espece"] == espece))
                      for espece in presentes_au_total},
        "observateurs": {k: len(v) for k, v in observateurs.items()},
        "observateurs_communs_entre_ensembles": communs,
        "licences": dict(Counter(e["licence"] for e in lignes)),
        "rejets": dict(Counter(e["rejet"] for e in journal if e.get("rejet"))),
        "images_entieres": dict(entieres),
        "reglages": {k: ds[k] for k in ("licences", "quality_grade", "max_observations", "photos_per_observation",
                                        "max_per_observer", "target_per_class", "split", "detector", "crop")},
    }
    (dossier / "manifest.json").write_text(json.dumps(manifeste, indent=1, ensure_ascii=False), encoding="utf-8")
    planche(dossier, presentes_au_total)
    print(json.dumps({k: manifeste[k] for k in ("imagettes", "observateurs", "observateurs_communs_entre_ensembles",
                                                 "licences", "rejets")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
