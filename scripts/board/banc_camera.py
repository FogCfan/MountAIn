#!/usr/bin/env python3
"""Banc caméra réel : la chaîne vue à travers l'optique, le capteur et l'exposition automatique.

Protocole : un écran affiche des photos de test ; la caméra de la carte
les regarde ; la J-Link lit ce que la chaîne en fait (``g_stats``, ``g_chain``, et ``g_vote`` si le firmware l'a).
Le cœur n'est jamais arrêté pendant ``jouer`` : les lectures se font à cœur en marche (à vérifier au premier essai).
Seule ``calibrer`` l'arrête une fois, pour lire l'image que voit le modèle (``rgb_image``). Rien n'est écrit sur la
carte ni en MRAM. Toute opération J-Link passe par le verrou de ``carte.py`` (``mountain.carte.verrou``).

    python scripts/board/banc_camera.py plan                                # images et présentations : PC seul
    python scripts/board/banc_camera.py calibrer --run DIR --build build/pipeline_runner_hp
    python scripts/board/banc_camera.py jouer --run DIR --build build/pipeline_runner_hp \\
        --classifier exports/npu/<classifieur>
    python scripts/board/banc_camera.py jouer --run DIR --sans-carte        # page seule, pour vérifier l'écran
    python scripts/board/banc_camera.py rapport --run DIR [--journal]       # tableau à partir de resultats.jsonl

Gestes humains : écran face à la carte, page ouverte en plein écran (adresse affichée par ``calibrer`` et
``jouer``), cadre blanc aligné sur le carré du LCD. Voir la note, §3.
"""

import argparse
import csv
import datetime
import functools
import http.server
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

# replay_chain.py et selftest_chain.py sont dans ce même dossier : on les importe, on ne les recopie pas.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay_chain import registres, session  # noqa: E402
from selftest_chain import decoder_resultat, disposition, symboles  # noqa: E402

from mountain import carte, paths  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ENTREE = 416                        # côté de l'entrée du détecteur (cpp/pipeline_runner)
TAILLES = (24, 32, 48, 96, 192)     # px dans l'entrée, côté le plus long de la boîte (24 = REQ-033)
LICENCES = ("cc0", "cc-by", "cc-by-sa")
ECRAN = (1920, 1080)
CADRE = 960                         # côté du carré 416 tracé à l'écran, en px d'écran (centré)
SEUIL_IOU = 0.3                     # « détecté » dans le banc (le rejeu par J-Link compte 0,5)
PAUSE_MS = 1500                     # stabilisation de l'exposition après l'affichage
LECTURES = 20                       # lectures par présentation, toutes les PAS_MS
PAS_MS = 200
MRAM = 0x80000000
PORT = 8765

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Banc caméra</title>
<style>html,body{margin:0;background:#808080;height:100%;overflow:hidden}
canvas{display:block;width:100vw;height:100vh;object-fit:contain}</style></head>
<body><canvas id="c" width="1920" height="1080"></canvas>
<script>
const c = document.getElementById('c'), g = c.getContext('2d');
const plan = new Map(), photos = new Map();
let W = 1920, H = 1080, C = 960, courant = null;
function dessiner() {
  const X0 = (W - C) / 2, Y0 = (H - C) / 2, pas = C / 8;
  g.fillStyle = '#808080'; g.fillRect(0, 0, W, H);
  g.save(); g.beginPath(); g.rect(X0, Y0, C, C); g.clip();
  if (courant === 'damier') {
    for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
      g.fillStyle = (i + j) % 2 ? '#000' : '#fff';
      g.fillRect(X0 + i * pas, Y0 + j * pas, pas, pas);
    }
    g.fillStyle = '#f00'; g.beginPath();   // marqueur d'orientation, au centre de la case (0, 0)
    g.arc(X0 + pas / 2, Y0 + pas / 2, pas / 4, 0, 2 * Math.PI); g.fill();
  } else if (plan.has(courant)) {
    const e = plan.get(courant);
    if (e.photo && photos.has(e.photo)) {
      const [x, y, w, h] = e.placement;
      g.drawImage(photos.get(e.photo), x, y, w, h);
    }
  }
  g.restore();
  g.strokeStyle = '#fff'; g.lineWidth = 2; g.strokeRect(X0, Y0, C, C);
}
async function charger() {
  const meta = await (await fetch('plan.json', {cache: 'no-store'})).json();
  W = meta.ecran[0]; H = meta.ecran[1]; C = meta.cadre;
  c.width = W; c.height = H;
  const texte = await (await fetch('plan.jsonl', {cache: 'no-store'})).text();
  for (const ligne of texte.split('\\n')) {
    if (!ligne.trim()) continue;
    const e = JSON.parse(ligne);
    plan.set(e.id, e);
    if (e.photo && !photos.has(e.photo)) {
      // pas d'attente ici : la boucle démarre sans attendre les images ; chaque image redessine à son arrivée
      const im = new Image();
      im.onload = () => dessiner();
      im.src = e.photo;
      photos.set(e.photo, im);
    }
  }
}
async function boucle() {
  try {
    const t = (await (await fetch('courant.txt', {cache: 'no-store'})).text()).trim();
    if (t !== courant) { courant = t; dessiner(); }
  } catch (e) { /* serveur occupé : on réessaie */ }
  setTimeout(boucle, 100);
}
charger().then(() => { dessiner(); boucle(); });
</script></body></html>
"""


# ---------------------------------------------------------------- géométrie

def origine(ecran=ECRAN, cadre=CADRE):
    """Coin haut-gauche du carré 416 à l'écran (px d'écran)."""
    return (ecran[0] - cadre) / 2, (ecran[1] - cadre) / 2


def grille_cadre(ecran=ECRAN, cadre=CADRE):
    """Coins intérieurs du damier de calibration, à l'écran : tableau (7, 7, 2), [ligne, colonne]."""
    x0, y0 = origine(ecran, cadre)
    pas = cadre / 8
    return np.array([[(x0 + pas * (i + 1), y0 + pas * (j + 1)) for i in range(7)] for j in range(7)])


def placer(boite, largeur, hauteur, taille, ecran=ECRAN, cadre=CADRE):
    """Place la photo pour que la plus grande côte de la boîte mesure ``taille`` px dans l'entrée (au
    réglage nominal, 416 px pour ``cadre`` px d'écran). Renvoie (placement, boîte à l'écran, côte à l'écran)."""
    x1, y1, x2, y2 = boite
    cote = max(x2 - x1, y2 - y1)
    s = taille * cadre / ENTREE / cote
    px = ecran[0] / 2 - (x1 + x2) / 2 * s
    py = ecran[1] / 2 - (y1 + y2) / 2 * s
    return [px, py, largeur * s, hauteur * s], [px + x1 * s, py + y1 * s, px + x2 * s, py + y2 * s], cote * s


def cadrer(largeur, hauteur, ecran=ECRAN, cadre=CADRE):
    """Photo sans animal, recouvrant le carré 416 (centrée)."""
    s = max(cadre / largeur, cadre / hauteur)
    pw, ph = largeur * s, hauteur * s
    x0, y0 = origine(ecran, cadre)
    return [x0 + (cadre - pw) / 2, y0 + (cadre - ph) / 2, pw, ph]


def vers_entree(boite, matrice):
    """Boîte à l'écran -> boîte dans l'entrée du détecteur, par ``[x, y, 1] @ matrice`` (matrice 3×2)."""
    x1, y1, x2, y2 = boite
    coins = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], dtype=float) @ matrice
    return [float(coins[:, 0].min()), float(coins[:, 1].min()), float(coins[:, 0].max()), float(coins[:, 1].max())]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ajuster(coins, marqueur, ecran=ECRAN, cadre=CADRE):
    """Matrice 3×2 ``M`` telle que ``[x, y, 1] @ M`` donne l'entrée pour un point de l'écran.

    Renvoie (M, résidu des coins en px, écart du marqueur en px). ``coins`` : les 49 coins détectés dans l'entrée,
    ligne par ligne ; ``marqueur`` : le centre du disque rouge, dans l'entrée. Un damier est symétrique : les coins
    seuls ne départagent pas les 8 correspondances de la grille (rotations, miroirs), qui donnent toutes un résidu
    nul. Le disque rouge posé sur la case (0, 0) les départage : on garde la correspondance qui le place le mieux.
    """
    grille = grille_cadre(ecran, cadre)
    x0, y0 = origine(ecran, cadre)
    marque_ecran = np.array([x0 + cadre / 16, y0 + cadre / 16, 1.0])   # centre de la case (0, 0)
    meilleur = None
    for rotations in range(4):
        for miroir in (False, True):
            g = np.rot90(grille, rotations, axes=(0, 1))
            if miroir:
                g = g[:, ::-1]
            ecran_pts = g.reshape(-1, 2)
            a = np.hstack([ecran_pts, np.ones((len(ecran_pts), 1))])
            m, *_ = np.linalg.lstsq(a, coins, rcond=None)
            residu = float(np.sqrt(np.mean((a @ m - coins) ** 2)))
            ecart = float(np.linalg.norm(marque_ecran @ m - marqueur))
            if meilleur is None or ecart < meilleur[2]:
                meilleur = (m, residu, ecart)
    return meilleur


def trouver_marqueur(image):
    """Centre (x, y) du disque rouge dans l'entrée, ou None."""
    rouge = image.astype(int)
    masque = (rouge[..., 0] > 150) & (rouge[..., 1] < 90) & (rouge[..., 2] < 90)
    if masque.sum() < 10:
        return None
    ys, xs = np.nonzero(masque)
    return np.array([xs.mean(), ys.mean()])


def matrice_nominale(ecran=ECRAN, cadre=CADRE):
    """Réglage sans calibration : mise à l'échelle 416/cadre, sans rotation."""
    k = ENTREE / cadre
    x0, y0 = origine(ecran, cadre)
    return np.array([[k, 0.0], [0.0, k], [-x0 * k, -y0 * k]])


# ---------------------------------------------------------------- fichiers

def lire_sources(dossier):
    with open(dossier / "sources.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def lire_pieges(dossier):
    """Images sans animal des pièges photographiques (boîtes vides)."""
    fichier = dossier / "frames.jsonl"
    if not fichier.exists():
        print(f"attention : {fichier} absent, pas d'image de pièges photographiques", flush=True)
        return []
    lignes = [json.loads(l) for l in fichier.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [l for l in lignes if not l.get("boites") and (dossier / l["image_entiere"]).exists()]


def copier_photo(source, images, index):
    if not source.exists():
        sys.exit(f"image absente : {source}")
    cible = images / f"{index:03d}{source.suffix.lower()}"
    shutil.copyfile(source, cible)
    with Image.open(source) as im:
        largeur, hauteur = im.size
    return f"images/{cible.name}", largeur, hauteur


def ecrire_page(dossier):
    (dossier / "index.html").write_text(PAGE, encoding="utf-8")


def lire_plan(dossier):
    meta = json.loads((dossier / "plan.json").read_text(encoding="utf-8"))
    entrees = [json.loads(l) for l in (dossier / "plan.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return meta, entrees


def ecrire_courant(dossier, identifiant):
    (dossier / "courant.txt").write_text(identifiant, encoding="utf-8")


def matrice_entree(dossier, meta):
    """Calibration du run si elle existe, sinon réglage nominal (signalé)."""
    fichier = dossier / "calibration.json"
    if fichier.exists():
        return np.array(json.loads(fichier.read_text(encoding="utf-8"))["matrice"], dtype=float)
    print("attention : pas de calibration.json, réglage nominal (416/cadre, sans rotation)", flush=True)
    return matrice_nominale(tuple(meta["ecran"]), meta["cadre"])


def demarrer_page(dossier, port):
    ecrire_page(dossier)   # toujours la page de ce script, même si le run a été fait avec une version précédente

    class Pas(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *args):
            pass

    serveur = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Pas, directory=str(dossier)))
    threading.Thread(target=serveur.serve_forever, daemon=True).start()
    return serveur


def arreter_page(dossier, serveur):
    ecrire_courant(dossier, "gris")
    serveur.shutdown()
    serveur.server_close()


# ---------------------------------------------------------------- plan

def cmd_plan(args):
    rng = random.Random(args.seed)
    dossier = Path(args.out).resolve() if args.out else (
        paths.ARTIFACTS / "banc_camera" / datetime.date.today().isoformat()).resolve()
    images = dossier / "images"
    images.mkdir(parents=True, exist_ok=True)
    tailles = sorted(set(args.tailles))

    candidats = {}
    for ligne in lire_sources(args.dataset):
        if ligne["ensemble"] == "test" and ligne["licence"] in LICENCES:
            candidats.setdefault(ligne["espece"], []).append(ligne)
    if not candidats:
        sys.exit(f"aucune image de test à licence libre dans {args.dataset}")

    entrees, index = [], 0
    for espece in sorted(candidats):
        choisis = sorted(candidats[espece], key=lambda l: l["fichier"])
        if len(choisis) < args.par_espece:
            sys.exit(f"{espece} : {len(choisis)} images de test libres, {args.par_espece} demandées")
        for ligne in rng.sample(choisis, args.par_espece):
            index += 1
            photo, largeur, hauteur = copier_photo(args.dataset / ligne["fichier"].replace("\\", "/"), images, index)
            boite = [float(ligne[c]) for c in ("x1", "y1", "x2", "y2")]
            for taille in tailles:
                placement, boite_ecran, cote = placer(boite, largeur, hauteur, taille)
                entrees.append({"espece": espece, "vide": False, "taille_cible": taille,
                                "cote_ecran_px": round(cote, 1), "photo": photo, "placement": placement,
                                "boite_ecran": boite_ecran, "source": ligne["fichier"],
                                "licence": ligne["licence"], "attribution": ligne["attribution"]})

    vides = lire_pieges(args.pieges)
    for position, cible in enumerate(rng.sample(vides, min(args.vides, len(vides)))):
        index += 1
        photo, largeur, hauteur = copier_photo(args.pieges / cible["image_entiere"], images, index)
        entrees.append({"espece": None, "vide": True, "taille_cible": None, "cote_ecran_px": None,
                        "photo": photo, "placement": cadrer(largeur, hauteur), "boite_ecran": None,
                        "source": cible["image_entiere"], "licence": cible.get("licence"),
                        "usage": "interne : licence non vérifiée"})
    rng.shuffle(entrees)
    entrees.append({"espece": None, "vide": True, "taille_cible": None, "cote_ecran_px": None, "photo": None,
                    "placement": None, "boite_ecran": None, "source": "fond gris"})
    for n, entree in enumerate(entrees, 1):
        entree["id"] = "gris" if entree["photo"] is None and entree["source"] == "fond gris" else f"p{n:03d}"

    with (dossier / "plan.jsonl").open("w", encoding="utf-8") as f:
        for entree in entrees:
            f.write(json.dumps(entree, ensure_ascii=False) + "\n")
    meta = {"ecran": list(ECRAN), "cadre": CADRE, "entree": ENTREE, "tailles": tailles, "graine": args.seed,
            "presentations_animal": sum(not e["vide"] for e in entrees),
            "presentations_vides": sum(e["vide"] for e in entrees), "genere": datetime.date.today().isoformat()}
    (dossier / "plan.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    ecrire_page(dossier)
    print(f"{meta['presentations_animal']} présentations d'animal ({len(tailles)} tailles), "
          f"{meta['presentations_vides']} vides, dans {dossier}", flush=True)


# ---------------------------------------------------------------- lecture J-Link

def point_d_arret(build):
    """Adresse de l'entrée de run_chain (boucle caméra), sans le bit Thumb, et la table des symboles."""
    table = symboles(build / "pipeline_runner.axf")
    entrees = [adresse for nom, (adresse, _) in table.items() if "run_chain" in nom]
    if len(entrees) != 1:
        sys.exit("run_chain introuvable dans pipeline_runner.axf")
    return entrees[0] & ~1, table


def capturer_image(device, arret, octets):
    """Arrête le cœur une fois à run_chain et relit le tampon d'image (RGB888) : ``octets`` octets."""
    blocs, brut = session(device, ["connect", "h", f"SetBP 0x{arret:08X} H", "g", "WaitHalt 5000", "regs",
                                   "ClrBP 1", "g"])
    lus = [registres(texte) for commande, texte in blocs if commande == "regs"]
    if not lus or lus[0].get("PC") != arret:
        sys.exit("le firmware n'atteint pas run_chain : carte branchée ? firmware de --build ? PD_DBSS ?\n"
                 + brut[-1200:])
    tampon = lus[0]["R0"]
    if tampon >= MRAM or tampon + octets > MRAM:
        sys.exit(f"tampon d'image en 0x{tampon:08X} : hors de la SRAM")
    with tempfile.TemporaryDirectory() as tmp:
        fichier = Path(tmp) / "damier.bin"
        session(device, ["connect", "h", f"SetBP 0x{arret:08X} H", "g", "WaitHalt 5000", "regs",
                         f"savebin {fichier.as_posix()}, 0x{tampon:08X}, 0x{octets:X}", "ClrBP 1", "g"])
        if not fichier.exists() or fichier.stat().st_size != octets:
            sys.exit("lecture de l'image incomplète : carte branchée ? voir la sortie J-Link")
        return fichier.read_bytes()


def lire_une_presentation(device, zones, tmp):
    """Une session J-Link : LECTURES fois les zones [(nom, adresse, taille)], cœur en marche.
    Renvoie la liste des lectures {nom: octets} qui ont abouti."""
    commandes = ["connect", f"Sleep {PAUSE_MS}"]
    for i in range(LECTURES):
        for nom, adresse, taille in zones:
            commandes.append(f"savebin {tmp.as_posix()}/{nom}_{i}.bin, 0x{adresse:08X}, 0x{taille:X}")
        if i + 1 < LECTURES:
            commandes.append(f"Sleep {PAS_MS}")
    session(device, commandes)
    lectures = []
    for i in range(LECTURES):
        fichiers = {nom: tmp / f"{nom}_{i}.bin" for nom, _, _ in zones}
        if not all(f.exists() and f.stat().st_size == taille for f, (_, _, taille) in
                   zip(fichiers.values(), zones)):
            break
        lectures.append({nom: f.read_bytes() for nom, f in fichiers.items()})
    return lectures


def mediane(valeurs):
    return float(np.median(valeurs)) if valeurs else None


def analyser(entree, lectures, nb, logits, especes, matrice):
    """Une présentation -> une ligne de résultats. ``lectures`` : [{"stats", "chain", "vote"?}]."""
    vues, capture, boucle, vote = {}, [], [], None
    for lecture in lectures:
        stats = np.frombuffer(lecture["stats"], dtype="<u4")
        if int(stats[0]) not in vues:   # une image de la caméra = une valeur de frame
            vues[int(stats[0])] = decoder_resultat(lecture["chain"], 0, nb, logits)
            capture.append(int(stats[1]))
            boucle.append(int(stats[3]))
        if "vote" in lecture:
            vote = np.frombuffer(lecture["vote"], dtype="<i4")
    if any(r["detections"] < 0 for r in vues.values()):
        return {"id": entree["id"], "erreur": "décodage négatif de la carte"}
    boite = vers_entree(entree["boite_ecran"], matrice) if entree.get("boite_ecran") else None

    retenues, meilleur = [], 0.0   # espèce de la détection qui retient l'écran, par image
    for r in vues.values():
        n = int(r["detections"])
        if boite is None:
            if n > 0:
                retenues.append(None)
            continue
        meilleur_image, espece_image = 0.0, None
        for i in range(n):
            recouvrement = iou(r["boites"][i, :4].tolist(), boite)
            if recouvrement > meilleur_image:
                meilleur_image = recouvrement
                espece_image = especes[r["especes"][i]] if r["especes"][i] >= 0 else None
        meilleur = max(meilleur, meilleur_image)
        if meilleur_image >= SEUIL_IOU:
            retenues.append(espece_image)

    predite = Counter(e for e in retenues if e).most_common(1)
    resume_vote = None
    if vote is not None:
        # VoteResult : frames, puis species, margin, weight, track (un tableau de DETECTION_MAX_DET entiers chacun)
        tableaux = vote[1:].reshape(4, -1)
        resume_vote = {"especes": tableaux[0][:nb].tolist(), "marges": tableaux[1][:nb].tolist()}
    return {"id": entree["id"], "espece": entree["espece"], "vide": entree["vide"],
            "taille_cible": entree["taille_cible"], "cote_ecran_px": entree["cote_ecran_px"],
            "boite_attendue_entree": [round(v, 1) for v in boite] if boite else None,
            "detecte": bool(retenues), "espece_predite": predite[0][0] if predite else None,
            "images_lues": len(vues), "images_detectees": len(retenues), "meilleur_iou": round(meilleur, 3),
            "capture_ms": mediane(capture), "loop_ms": mediane(boucle), "vote": resume_vote}


def cmd_jouer(args):
    dossier = args.run
    meta, entrees = lire_plan(dossier)
    serveur = demarrer_page(dossier, args.port)
    print(f"ouvrir http://127.0.0.1:{args.port}/ sur l'écran, en plein écran (F11)", flush=True)
    try:
        if args.sans_carte:
            for entree in entrees:
                ecrire_courant(dossier, entree["id"])
                time.sleep(args.attente)
            return
        matrice = matrice_entree(dossier, meta)
        arret, table = point_d_arret(args.build)
        if "g_chain" not in table or "g_stats" not in table:
            sys.exit("g_chain ou g_stats introuvable dans pipeline_runner.axf")
        adresse_chain, taille_chain = table["g_chain"]
        adresse_stats, taille_stats = table["g_stats"]
        zones = [("stats", adresse_stats, taille_stats), ("chain", adresse_chain, taille_chain)]
        if "g_vote" in table:
            zones.append(("vote", table["g_vote"][0], table["g_vote"][1]))
        nb, logits = disposition(taille_chain - 28)
        especes = json.loads((args.classifier / "model_io.json").read_text(encoding="utf-8"))["params"]["classes"]
        echecs = 0
        with carte.verrou("banc caméra : lecture J-Link (banc_camera.py jouer)", attente=args.attendre), \
                (dossier / "resultats.jsonl").open("w", encoding="utf-8") as sortie, \
                tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for n, entree in enumerate(entrees, 1):
                ecrire_courant(dossier, entree["id"])
                lectures = lire_une_presentation(args.device, zones, tmp)
                if not lectures:
                    ligne = {"id": entree["id"], "erreur": "lecture J-Link incomplète"}
                    echecs += 1
                else:
                    ligne = analyser(entree, lectures, nb, logits, especes, matrice)
                    echecs = 0
                sortie.write(json.dumps(ligne, ensure_ascii=False) + "\n")
                sortie.flush()
                print(f"{n}/{len(entrees)} {entree['id']} "
                      f"{ligne.get('erreur', 'détecté' if ligne.get('detecte') else 'non détecté')}", flush=True)
                if echecs >= 3:
                    sys.exit("trois lectures J-Link échouées de suite : carte débranchée ou firmware absent")
    finally:
        arreter_page(dossier, serveur)


# ---------------------------------------------------------------- calibration

def trouver_coins(image):
    import cv2   # importé ici : seul calibrer en a besoin

    gris = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    trouve, coins = cv2.findChessboardCorners(gris, (7, 7))
    if not trouve:
        return None
    coins = cv2.cornerSubPix(gris, coins, (5, 5), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    return coins.reshape(-1, 2).astype(float)


def cmd_calibrer(args):
    dossier = args.run
    meta, _ = lire_plan(dossier)
    arret, _ = point_d_arret(args.build)
    serveur = demarrer_page(dossier, args.port)
    ecrire_courant(dossier, "damier")
    print(f"ouvrir http://127.0.0.1:{args.port}/ sur l'écran, en plein écran ; cadrer le damier dans le cadre blanc",
          flush=True)
    try:
        input("Entrée quand le damier est cadré : ")
        with carte.verrou("banc caméra : calibration (banc_camera.py calibrer)", attente=args.attendre):
            octets = capturer_image(args.device, arret, ENTREE * ENTREE * 3)
    finally:
        arreter_page(dossier, serveur)
    image = np.frombuffer(octets, dtype=np.uint8).reshape(ENTREE, ENTREE, 3)
    Image.fromarray(image).save(dossier / "damier_vu.png")
    coins = trouver_coins(image)
    if coins is None:
        sys.exit(f"damier non trouvé dans {dossier / 'damier_vu.png'} : cadrage, lumière, reflets ?")
    marqueur = trouver_marqueur(image)
    if marqueur is None:
        sys.exit(f"disque rouge introuvable dans {dossier / 'damier_vu.png'} : cadrage, lumière ?")
    matrice, residu, ecart = ajuster(coins, marqueur, tuple(meta["ecran"]), meta["cadre"])
    if residu > 2.0 or ecart > 12.0:
        sys.exit(f"calibration douteuse : résidu {residu:.2f} px, marqueur à {ecart:.1f} px ; voir damier_vu.png")
    lineaire = matrice[:2, :]
    k = math.sqrt(abs(np.linalg.det(lineaire[:, :2])))
    rotation = math.degrees(math.atan2(lineaire[0, 1], lineaire[0, 0]))
    if max(meta["tailles"]) / k > meta["cadre"]:
        sys.exit(f"{max(meta['tailles'])} px dans l'entrée ne tiennent pas dans le cadre de {meta['cadre']} px "
                 f"d'écran : éloigner l'écran")
    resultat = {"matrice": matrice.tolist(), "k_entree_par_px_ecran": round(k, 4),
                "rotation_deg": round(rotation, 1), "miroir": bool(np.linalg.det(lineaire[:, :2]) < 0),
                "retournement": abs(rotation) > 135, "residu_px": round(residu, 3),
                "date": datetime.date.today().isoformat()}
    (dossier / "calibration.json").write_text(json.dumps(resultat, indent=1), encoding="utf-8")
    print(f"k = {k:.4f} px d'entrée par px d'écran, rotation {rotation:.1f}°, miroir {resultat['miroir']}, "
          f"résidu {residu:.2f} px", flush=True)


# ---------------------------------------------------------------- rapport

def resumer(lignes):
    """Tableau de synthèse des lignes de resultats.jsonl. Les lignes en erreur sont comptées à part."""
    erreurs = [l for l in lignes if "erreur" in l]
    valides = [l for l in lignes if "erreur" not in l]
    animaux = [l for l in valides if not l["vide"]]
    vides = [l for l in valides if l["vide"]]

    def taux(liste, condition):
        return {"detectes": sum(bool(condition(l)) for l in liste), "total": len(liste)}

    tailles = sorted({l["taille_cible"] for l in animaux})
    especes = sorted({l["espece"] for l in animaux})
    detectes = [l for l in animaux if l["detecte"]]
    return {"presentations": len(lignes), "incomplets": len(erreurs),
            "animaux": taux(animaux, lambda l: l["detecte"]),
            "par_taille": {t: taux([l for l in animaux if l["taille_cible"] == t], lambda l: l["detecte"])
                           for t in tailles},
            "par_espece": {e: taux([l for l in animaux if l["espece"] == e], lambda l: l["detecte"])
                           for e in especes},
            "espece_correcte_si_detecte": taux(detectes, lambda l: l["espece_predite"] == l["espece"]),
            "fausses_alarmes": taux(vides, lambda l: l["detecte"]),
            "capture_ms_median": mediane([l["capture_ms"] for l in valides if l.get("capture_ms") is not None]),
            "boucle_ms_median": mediane([l["loop_ms"] for l in valides if l.get("loop_ms") is not None])}


def pourcent(part):
    return f"{part['detectes']}/{part['total']}" + (f" ({100 * part['detectes'] / part['total']:.1f} %)"
                                                    if part["total"] else "")


def markdown(res, source):
    lignes = [f"# Banc caméra : rapport", "", f"Source : `{source}`. Présentations : {res['presentations']} "
              f"({res['incomplets']} en erreur, exclues).", "",
              f"- Rappel global sur les animaux : {pourcent(res['animaux'])}",
              f"- Espèce correcte parmi les animaux détectés : {pourcent(res['espece_correcte_si_detecte'])}",
              f"- Fausses alarmes sur écran vide : {pourcent(res['fausses_alarmes'])}",
              f"- Temps médians : capture {res['capture_ms_median']} ms, tour complet {res['boucle_ms_median']} ms",
              "", "## Rappel par taille (px dans l'entrée)", "", "| taille | détectés |", "|---|---|"]
    lignes += [f"| {t} px | {pourcent(v)} |" for t, v in res["par_taille"].items()]
    lignes += ["", "## Rappel par espèce", "", "| espèce | détectés |", "|---|---|"]
    lignes += [f"| {e} | {pourcent(v)} |" for e, v in res["par_espece"].items()]
    return "\n".join(lignes) + "\n"


def cmd_rapport(args):
    dossier = args.run
    lignes = [json.loads(l) for l in (dossier / "resultats.jsonl").read_text(encoding="utf-8").splitlines()
              if l.strip()]
    res = resumer(lignes)
    texte = markdown(res, dossier / "resultats.jsonl")
    (dossier / "rapport.md").write_text(texte, encoding="utf-8")
    print(texte, flush=True)
    if args.journal:
        metriques = [f"rappel_{t}px={v['detectes'] / v['total']:.3f}" for t, v in res["par_taille"].items() if v["total"]]
        if res["animaux"]["total"]:
            metriques.append(f"rappel_global={res['animaux']['detectes'] / res['animaux']['total']:.3f}")
        if res["fausses_alarmes"]["total"]:
            metriques.append(f"fausses_alarmes={res['fausses_alarmes']['detectes'] / res['fausses_alarmes']['total']:.3f}")
        commande = [sys.executable, str(REPO / "scripts" / "bench" / "mesures.py"), "ajouter", "--sujet", "banc-camera",
                    "--etiquette", "MESURÉ", "--titre", f"Banc caméra, {dossier.name}", "--commande",
                    f"python scripts/board/banc_camera.py rapport --run {dossier}"]
        for m in metriques:
            commande += ["--m", m]
        subprocess.run(commande, check=True)


# ---------------------------------------------------------------- ligne de commande

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="action", required=True)

    p = sp.add_parser("plan", help="images et présentations (PC seul)")
    p.add_argument("--dataset", type=Path, default=REPO / "data/datasets/inat/faune")
    p.add_argument("--pieges", type=Path, default=REPO / "data/datasets/camera_traps/missouri")
    p.add_argument("--tailles", type=int, nargs="+", default=list(TAILLES))
    p.add_argument("--par-espece", type=int, default=6)
    p.add_argument("--vides", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, help="dossier du run (défaut : artifacts/banc_camera/<date>)")
    p.set_defaults(func=cmd_plan)

    p = sp.add_parser("calibrer", help="damier : k, rotation et miroir (arrête le cœur une fois)")
    p.add_argument("--run", type=Path, required=True, help="dossier produit par plan")
    p.add_argument("--build", type=Path, required=True, help="dossier de build du firmware (pipeline_runner.axf)")
    p.add_argument("--device", default="AE722F80F55D5_HP")
    p.add_argument("--port", type=int, default=PORT, help="port de la page locale")
    p.add_argument("--attendre", type=float, default=900, help="secondes d'attente du verrou de la carte")
    p.set_defaults(func=cmd_calibrer)

    p = sp.add_parser("jouer", help="présentations, lectures J-Link (cœur en marche)")
    p.add_argument("--run", type=Path, required=True, help="dossier produit par plan")
    p.add_argument("--build", type=Path, help="dossier de build du firmware (absent avec --sans-carte)")
    p.add_argument("--classifier", type=Path, help="dossier d'export du classifieur (model_io.json)")
    p.add_argument("--sans-carte", action="store_true", help="page seule, sans J-Link")
    p.add_argument("--attente", type=float, default=6.0, help="secondes par présentation avec --sans-carte")
    p.add_argument("--device", default="AE722F80F55D5_HP")
    p.add_argument("--port", type=int, default=PORT, help="port de la page locale")
    p.add_argument("--attendre", type=float, default=900, help="secondes d'attente du verrou de la carte")
    p.set_defaults(func=cmd_jouer)

    p = sp.add_parser("rapport", help="tableau à partir de resultats.jsonl")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--journal", action="store_true", help="écrire le résumé dans artifacts/mesures/")
    p.set_defaults(func=cmd_rapport)

    args = ap.parse_args()
    if args.action == "jouer" and not args.sans_carte and (args.build is None or args.classifier is None):
        ap.error("jouer sur la carte demande --build et --classifier (ou --sans-carte)")
    args.func(args)


if __name__ == "__main__":
    main()
