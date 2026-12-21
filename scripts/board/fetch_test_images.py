#!/usr/bin/env python3
# Constitue un jeu d'images de test pour le MobileNetV2 « animaux » qui tourne sur la carte
# (scripts/npu/sdk_mobilenetv2_animaux.py, docs/GUIDE_CARTE.md §6).
#
# Source : iNaturalist, observations dont la photo est sous licence libre (CC0, CC BY, CC BY-SA), triées par
# nombre de favoris, une seule photo par observateur. Chaque image est décodée puis réenregistrée en JPEG
# (côté le plus long ≤ 1024 px) ; les fichiers téléchargés ne sont jamais écrits tels quels.
#
# Sorties, dans le dossier --out (non versionné : data/datasets/ est ignoré par git) :
#   <espèce>_<n>.jpg   images à afficher face à la caméra
#   crops_224/         carré central réduit à 224 px, comme preprocess.to_square_rgb de l'exemple du SDK :
#                      ce que voit le modèle sur PC (à passer à sdk_mobilenetv2_animaux.py --eval)
#   sources.csv        espèce, classe ImageNet attendue, observation, auteur et licence de chaque image
#   index.html         diaporama plein écran pour montrer les images à la caméra
#
# Les licences CC BY et CC BY-SA imposent de citer l'auteur si les images sont montrées (vidéo, rapport) :
# l'attribution est dans sources.csv.
#
#   python3 scripts/board/fetch_test_images.py --out data/datasets/test_animaux
import argparse
import csv
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

API = "https://api.inaturalist.org/v1"
USER_AGENT = "mountain-test-images/0.1"
LICENCES = "cc0,cc-by,cc-by-sa"
COTE_MAX = 1024
TAILLE_MODELE = 224
LABELS_DEFAUT = Path("external/organisateur/alif_aidge_sdk/examples/mobilenetv2/model/imagenet_labels.txt")

# (nom de fichier, nom français, taxon iNaturalist, indice ImageNet attendu ou None, remarque, qualité iNaturalist)
# Faune des Alpes, plus deux animaux domestiques fréquents en alpage. Les espèces absentes d'ImageNet (chamois,
# cerfs, aigle royal) montrent ce que répond le modèle quand la bonne classe n'existe pas.
ESPECES = [
    ("bouquetin", "bouquetin des Alpes", "Capra ibex", 350, "", "research"),
    ("chamois", "chamois", "Rupicapra rupicapra", None, "absent d'ImageNet", "research"),
    ("marmotte", "marmotte des Alpes", "Marmota marmota", 336, "", "research"),
    ("renard", "renard roux", "Vulpes vulpes", 277, "", "research"),
    ("loup", "loup gris", "Canis lupus", 269, "", "research"),
    ("ours", "ours brun", "Ursus arctos", 294, "", "research"),
    ("lynx", "lynx boréal", "Lynx lynx", 287, "", "research"),
    ("sanglier", "sanglier", "Sus scrofa", 342, "", "research"),
    ("blaireau", "blaireau européen", "Meles meles", 362, "", "research"),
    ("lievre_variable", "lièvre variable", "Lepus timidus", 331, "", "research"),
    ("lievre_europe", "lièvre d'Europe", "Lepus europaeus", 331, "", "research"),
    ("hermine", "hermine", "Mustela erminea", 356, "classe la plus proche (weasel)", "research"),
    ("ecureuil", "écureuil roux", "Sciurus vulgaris", 335, "espèce américaine voisine (fox squirrel)", "research"),
    ("herisson", "hérisson d'Europe", "Erinaceus europaeus", 334, "", "research"),
    ("cerf", "cerf élaphe", "Cervus elaphus", None, "absent d'ImageNet", "research"),
    ("chevreuil", "chevreuil", "Capreolus capreolus", None, "absent d'ImageNet", "research"),
    ("lagopede", "lagopède alpin", "Lagopus muta", 81, "", "research"),
    ("tetras_lyre", "tétras lyre", "Lyrurus tetrix", 80, "", "research"),
    ("geai", "geai des chênes", "Garrulus glandarius", 17, "", "research"),
    ("pie", "pie bavarde", "Pica pica", 18, "", "research"),
    ("aigle_royal", "aigle royal", "Aquila chrysaetos", None, "absent d'ImageNet (kite, bald eagle voisins)",
     "research"),
    ("mouton", "mouton (domestique)", "Ovis aries", 348, "", "casual"),
    ("vache", "vache (domestique)", "Bos taurus", 345, "", "casual"),
]

# Observations écartées après examen des images : animal absent ou méconnaissable (squelette, déguisement,
# paysage), ou autre animal au premier plan. Rempli à la main, pour que le jeu se régénère à l'identique.
EXCLUES = {
    6093990, 6173353, 12766556, 19192745, 30050227, 33152504, 36420929, 38052394, 43055204, 52303575, 57107642,
    62602632, 67546112, 73963295, 80030110, 86769213, 89398521, 89575669, 98495323, 111954567, 117222875, 119441374,
    133366863, 133820843, 134852858, 154969338, 161648139, 171076616, 181615396, 193343054, 194198854, 200173579,
    201812334, 206025859, 223687035, 241136764, 250518551, 258063501, 259712190, 260696914, 273468944, 311991839,
    334730318, 338316139, 342345198,
}


def get(url, tentatives=3):
    """Requête HTTP GET avec un User-Agent générique ; quelques nouvelles tentatives si le réseau coupe."""
    for i in range(tentatives):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError as e:
            if i == tentatives - 1:
                raise
            print(f"    nouvel essai ({e})", flush=True)
            time.sleep(3)


def identifiant_taxon(taxon):
    """Identifiant iNaturalist du taxon, par son nom scientifique exact.

    Le paramètre taxon_name des observations fait une recherche approchée : avec lui, « Ursus arctos » ramenait
    des ours blancs et « Pica pica » des pics. On résout donc d'abord le nom exact."""
    params = {"q": taxon, "per_page": 30}
    for t in json.loads(get(f"{API}/taxa?{urllib.parse.urlencode(params)}"))["results"]:
        if t["name"] == taxon:
            return t["id"]
    raise LookupError(f"taxon introuvable : {taxon}")


def observations(id_taxon, qualite, nb):
    """Observations du taxon avec photo sous licence libre, les plus mises en favori d'abord."""
    params = {"taxon_id": id_taxon, "photos": "true", "photo_license": LICENCES, "order_by": "votes",
              "order": "desc", "per_page": max(30, 5 * nb)}
    if qualite:
        params["quality_grade"] = qualite
    return json.loads(get(f"{API}/observations?{urllib.parse.urlencode(params)}"))["results"]


def carre_central(img, taille=TAILLE_MODELE):
    """Même recadrage que preprocess.to_square_rgb de l'exemple du SDK : carré central, réduction bilinéaire."""
    w, h = img.size
    cote = min(w, h)
    gauche, haut = (w - cote) // 2, (h - cote) // 2
    return img.crop((gauche, haut, gauche + cote, haut + cote)).resize((taille, taille), Image.BILINEAR)


def ecrire_diaporama(dossier, lignes):
    """Diaporama plein écran, sans dépendance.

    Par défaut, chaque image est réduite à son carré central, agrandi à toute la hauteur de l'écran : c'est la
    zone que voit le modèle (carré central de la caméra) et celle qu'évalue sdk_mobilenetv2_animaux.py --eval.
    Touches : ← → ou espace pour naviguer, c carré central / image entière, + et - pour agrandir ou réduire,
    0 pour revenir à la taille d'origine, i pour la légende, f ou un clic pour le plein écran."""
    images = [{"f": l["fichier"], "t": f"{l['nom_fr']} — attendu : {l['attendu']}"} for l in lignes]
    page = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>Images de test — MobileNetV2 animaux</title>
<style>
  html, body {{ margin: 0; height: 100%; background: #000; overflow: hidden; cursor: none; }}
  #cadre {{ position: fixed; left: 50%; top: 50%; width: 100vw; height: 100vh; overflow: hidden; }}
  body.carre #cadre {{ width: min(100vw, 100vh); height: min(100vw, 100vh); }}
  img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  body.carre img {{ object-fit: cover; }}
  #legende {{ position: fixed; left: 8px; bottom: 6px; color: #888; font: 14px sans-serif; }}
</style></head>
<body class="carre"><div id="cadre"><img id="image" alt=""></div><div id="legende"></div>
<script>
const images = {json.dumps(images, ensure_ascii=False)};
let i = 0, legende = true, zoom = 1;
function montrer() {{
  document.getElementById("image").src = images[i].f;
  document.getElementById("cadre").style.transform = `translate(-50%, -50%) scale(${{zoom}})`;
  const l = document.getElementById("legende");
  const mode = document.body.classList.contains("carre") ? "carré central" : "image entière";
  l.textContent = `${{i + 1}}/${{images.length}}  ${{images[i].f}}  ${{images[i].t}}  [${{mode}}, ×${{zoom.toFixed(1)}}]`;
  l.style.display = legende ? "block" : "none";
}}
function pleinEcran() {{
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen();
}}
document.addEventListener("keydown", e => {{
  if (e.key === "ArrowRight" || e.key === " ") i = (i + 1) % images.length;
  else if (e.key === "ArrowLeft") i = (i - 1 + images.length) % images.length;
  else if (e.key === "c") document.body.classList.toggle("carre");
  else if (e.key === "+" || e.key === "=") zoom = Math.min(zoom * 1.1, 5);
  else if (e.key === "-") zoom = Math.max(zoom / 1.1, 0.2);
  else if (e.key === "0") zoom = 1;
  else if (e.key === "i") legende = !legende;
  else if (e.key === "f") pleinEcran();
  else return;
  e.preventDefault(); montrer();
}});
document.addEventListener("click", pleinEcran);
montrer();
</script></body></html>
"""
    (dossier / "index.html").write_text(page, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Images de test sous licence libre pour le MobileNetV2 animaux")
    ap.add_argument("--out", type=Path, required=True, help="dossier de sortie, créé s'il n'existe pas")
    ap.add_argument("--par-espece", type=int, default=4, help="images par espèce (défaut : 4)")
    ap.add_argument("--labels", type=Path, default=LABELS_DEFAUT, help="imagenet_labels.txt de l'exemple du SDK")
    args = ap.parse_args()

    labels = [l.split(",")[0].strip() for l in args.labels.read_text().splitlines() if l.strip()]
    (args.out / "crops_224").mkdir(parents=True, exist_ok=True)
    lignes = []
    for cle, nom_fr, taxon, indice, remarque, qualite in ESPECES:
        attendu = f"{indice} {labels[indice]}" if indice is not None else "aucune classe"
        if remarque:
            attendu += f" ({remarque})"
        print(f"{taxon} : attendu {attendu}", flush=True)
        try:
            resultats = observations(identifiant_taxon(taxon), qualite, args.par_espece)
        except (OSError, LookupError) as e:
            print(f"    échec de l'API : {e}", flush=True)
            continue
        observateurs, n = set(), 0
        for obs in resultats:
            if n == args.par_espece:
                break
            login = (obs.get("user") or {}).get("login")
            photos = obs.get("photos") or []
            nom = (obs.get("taxon") or {}).get("name", "")
            if not photos or login in observateurs or obs["id"] in EXCLUES or not nom.startswith(taxon):
                continue
            photo = photos[0]
            if photo.get("license_code") not in LICENCES.split(","):
                continue
            url = photo["url"].replace("/square.", "/large.")
            try:
                img = Image.open(io.BytesIO(get(url)))
                img = img.convert("RGB")
            except Exception as e:  # image illisible ou réseau : on passe à la suivante
                print(f"    {url} ignorée : {e}", flush=True)
                continue
            img.thumbnail((COTE_MAX, COTE_MAX))
            n += 1
            observateurs.add(login)
            fichier = f"{cle}_{n}.jpg"
            img.save(args.out / fichier, quality=90)
            carre_central(img).save(args.out / "crops_224" / fichier, quality=95)
            lignes.append({"fichier": fichier, "nom_fr": nom_fr, "taxon": nom, "id_observation": obs["id"],
                           "indice_imagenet": "" if indice is None else indice, "attendu": attendu,
                           "observation": obs.get("uri", ""), "attribution": photo.get("attribution", ""),
                           "licence": photo["license_code"]})
            time.sleep(0.3)
        print(f"    {n} image(s)", flush=True)
        time.sleep(1)  # l'API d'iNaturalist demande de rester sous 60 requêtes par minute

    if not lignes:
        print("aucune image téléchargée (réseau ? certificats : voir SSL_CERT_FILE)", flush=True)
        return 1
    with open(args.out / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    ecrire_diaporama(args.out, lignes)
    print(f"{len(lignes)} images dans {args.out} ; diaporama : {args.out / 'index.html'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
