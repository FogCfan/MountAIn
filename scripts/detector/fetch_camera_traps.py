#!/usr/bin/env python3
# Récupère des images de pièges photographiques annotées à la main, avec des images sans animal, pour mesurer le
# détecteur dans le domaine visé (cf. REQ-010, REQ-017, REQ-018).
#
# Les jeux tirés d'iNaturalist ne suffisent pas : ce sont des photos cadrées sur l'animal, leur boîte de référence
# vient du détecteur lui-même, et aucune n'est vide. Sur le terrain, la plupart des images sont vides : le taux
# de fausses alarmes ne se mesure que sur de telles images.
#
# Jeu : Missouri Camera Traps (LILA BC), https://lila.science/datasets/missouricameratraps
#   licence   Community Data License Agreement - Permissive, version 1.0
#   citation  Zhang, Z., He, Z., Cao, G., & Cao, W. (2016). Animal detection from highly cluttered natural scenes
#             using spatiotemporal object region proposals and patch verification. IEEE Transactions on
#             Multimedia, 18(10), 2079-2092.
# Seules deux parties du jeu servent de vérité terrain :
#   * les images dont toutes les boîtes sont tracées (n_boxes égal au nombre de boîtes annotées) ;
#   * les images notées « empty », image par image.
# Les 23 000 autres images n'ont qu'une étiquette par séquence : l'animal peut manquer sur l'image.
# Ce jeu ne figure pas dans la liste publiée des données d'entraînement de MegaDetector (v3 à v5) ; pour MDv6,
# aucune liste n'est publiée. « Jamais vu par le modèle » reste donc une hypothèse.
#
# Sorties, dans data/datasets/camera_traps/missouri/ (non versionné) :
#   images/...       les images, sous leur chemin d'origine
#   frames.jsonl     une ligne par image : image_entiere, largeur, hauteur, boites [[x1, y1, x2, y2], ...] en
#                    pixels (liste vide pour une image sans animal), categorie (nom du jeu), espece (classe du
#                    classifieur de l'équipe quand elle existe, sinon null)
# Reprise possible : une image déjà présente n'est pas retéléchargée. Bibliothèque standard seule :
#   python scripts/detector/fetch_camera_traps.py [--max-images N]
import argparse
import io
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mountain import paths  # noqa: E402

BASE = "https://storage.googleapis.com/public-datasets-lila/missouricameratraps"
METADONNEES = f"{BASE}/missouri_camera_traps_set1_1.21.json.zip"
AGENT = "mountain-detector/0.1"
LICENCE = "CDLA-Permissive-1.0"
# Catégories du jeu qui sont des espèces de nos classifieurs (listes equipe5 et alpes10 de
# configs/classifier_mobilenetv2.yaml). L'écureuil du jeu (« red_squirrel ») n'y est pas : son dossier est rangé
# avec les espèces du Panama, ce n'est sans doute pas l'écureuil roux d'Europe. Le mouflon n'est dans aucune liste.
ESPECES = {"roe_deer": "chevreuil", "wild_boar": "sanglier", "red_fox": "renard", "red_deer": "cerf",
           "european_hare": "lievre"}


def lire(adresse):
    requete = urllib.request.Request(adresse.replace(" ", "%20"), headers={"User-Agent": AGENT})
    with urllib.request.urlopen(requete, timeout=120) as reponse:
        return reponse.read()


def main():
    ap = argparse.ArgumentParser(
        description="Images de pièges photographiques annotées à la main (Missouri Camera Traps)")
    ap.add_argument("--out", type=Path, default=paths.CAMERA_TRAP_DATASETS / "missouri")
    ap.add_argument("--max-images", type=int, help="pour un essai : nombre d'images, au plus")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    archive = zipfile.ZipFile(io.BytesIO(lire(METADONNEES)))
    donnees = json.load(archive.open(archive.namelist()[0]))
    categories = {c["id"]: c["name"] for c in donnees["categories"]}
    annotations = {}
    for a in donnees["annotations"]:
        annotations.setdefault(a["image_id"], []).append(a)

    lignes = []
    for image in donnees["images"]:
        if "n_boxes" not in image:
            continue   # étiquette de séquence seulement
        notes = annotations.get(image["id"], [])
        boites = [a["bbox"] for a in notes if "bbox" in a]
        if len(boites) != image["n_boxes"]:
            continue   # des animaux de l'image ne sont pas tracés
        noms = sorted({categories[a["category_id"]] for a in notes})
        if len(noms) != 1 or (noms[0] == "empty") != (not boites):
            continue
        lignes.append({"image_entiere": f"images/{image['file_name']}", "largeur": image["width"],
                       "hauteur": image["height"],
                       "boites": [[round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)]
                                  for x, y, w, h in boites],
                       "categorie": noms[0], "espece": ESPECES.get(noms[0]), "licence": LICENCE,
                       "source": f"{BASE}/images/{image['file_name']}"})
    lignes.sort(key=lambda l: l["image_entiere"])
    if args.max_images:
        lignes = lignes[::max(1, len(lignes) // args.max_images)][:args.max_images]
    print(f"{sum(bool(l['boites']) for l in lignes)} images avec boîtes, {sum(not l['boites'] for l in lignes)} sans "
          f"animal", flush=True)

    def telecharger(ligne):
        chemin = args.out / ligne["image_entiere"]
        if not (chemin.exists() and chemin.stat().st_size > 0):
            try:
                octets = lire(ligne["source"])
            except OSError as erreur:
                print(f"  échec : {ligne['source']} ({erreur})", flush=True)
                return False
            chemin.parent.mkdir(parents=True, exist_ok=True)
            chemin.write_bytes(octets)
        # Un JPEG complet finit par le marqueur FFD9 : une image du jeu est tronquée à la source
        with open(chemin, "rb") as f:
            f.seek(-2, 2)
            complet = f.read() == b"\xff\xd9"
        if not complet:
            print(f"  image tronquée, écartée : {ligne['image_entiere']}", flush=True)
        return complet

    with ThreadPoolExecutor(args.workers) as pool:
        presentes = list(pool.map(telecharger, lignes))
    gardees = [l for l, ok in zip(lignes, presentes) if ok]
    (args.out / "frames.jsonl").write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in gardees),
                                           encoding="utf-8")
    par_categorie = {}
    for l in gardees:
        par_categorie[l["categorie"]] = par_categorie.get(l["categorie"], 0) + 1
    print(f"{len(gardees)} images sur {len(lignes)} dans {args.out}", flush=True)
    print(json.dumps(dict(sorted(par_categorie.items())), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
