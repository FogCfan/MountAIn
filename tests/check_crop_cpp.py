#!/usr/bin/env python3
"""Compare le recadrage C++ du M55 à la référence Python (cf. REQ-013).

Le module de ``cpp/crop/`` est compilé pour l'hôte, puis chaque cas est traité deux fois : par ``mountain.crop``
et par le binaire hôte. Le carré de recadrage et les octets de l'imagette doivent être identiques : le calcul est
en entiers des deux côtés, il n'y a pas de tolérance.

Cas, tirés au hasard avec une graine fixe : images carrées ou non, imagettes de 96, 128 ou d'une autre taille,
marges diverses, et des boîtes de toutes sortes — petites (agrandissement), grandes (réduction), collées aux
bords, débordant de l'image, d'un pixel, vides ou à l'envers (refusées), à coordonnées entières (arrondis au
demi-pixel). S'y ajoutent les images de ``data/samples/``, s'il y en a, avec des boîtes tirées au hasard.

Le contrôle vérifie aussi que le carré de la carte est celui de ``mountain.preprocess.square_crop_box``, à
l'arrondi près : c'est la géométrie sur laquelle le classifieur a été entraîné.

Demande CMake et un compilateur C++ ; ni modèle ni Aidge.

    python tests/check_crop_cpp.py
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mountain import paths
from mountain.crop import crop, square_rect
from mountain.preprocess import square_crop_box

BINAIRE = paths.HOST_CROP_BUILD / "host_crop"


def compiler():
    source = paths.CPP_CROP / "host_test"
    for commande in (["cmake", "-S", str(source), "-B", str(paths.HOST_CROP_BUILD)],
                     ["cmake", "--build", str(paths.HOST_CROP_BUILD)]):
        resultat = subprocess.run(commande, capture_output=True, text=True)
        if resultat.returncode:
            sys.exit(f"échec de {' '.join(commande)} :\n{resultat.stdout}{resultat.stderr}")


def lancer_cpp(dossier, cas):
    """Écrit le cas au format de cpp/crop/host_test/host_crop.cpp, lance le binaire et relit ses imagettes."""
    image, boites, taille = cas["image"], cas["boites"], cas["taille"]
    entree, sortie = dossier / "entree.bin", dossier / "sortie.bin"
    with open(entree, "wb") as f:
        f.write(struct.pack("<iiiif", image.shape[1], image.shape[0], taille, len(boites), cas["marge"]))
        f.write(np.ascontiguousarray(image, dtype=np.uint8).tobytes())
        f.write(np.asarray(boites, dtype="<f4").tobytes())
    resultat = subprocess.run([str(BINAIRE), str(entree), str(sortie)], capture_output=True, text=True)
    if resultat.returncode:
        return None, resultat.stderr.strip()
    donnees, position, imagettes = sortie.read_bytes(), 0, []
    for _ in boites:
        ok, *rect = struct.unpack_from("<5i", donnees, position)
        position += 20
        if not ok:
            imagettes.append(None)
            continue
        octets = taille * taille * 3
        imagettes.append((np.frombuffer(donnees, dtype=np.uint8, count=octets, offset=position)
                          .reshape(taille, taille, 3), tuple(rect)))
        position += octets
    return (imagettes, None) if position == len(donnees) else (None, "sortie de taille inattendue")


def boites_au_hasard(rng, largeur, hauteur, nombre):
    """Boîtes (x1, y1, x2, y2) en simple précision, de toutes les sortes citées dans l'en-tête."""
    boites = []
    for i in range(nombre):
        sorte = i % 8
        if sorte == 0:        # petite : l'imagette est un agrandissement
            w, h = rng.uniform(4, 40, 2)
        elif sorte == 1:      # grande : réduction, jusqu'à toute l'image
            w, h = rng.uniform(0.5, 1.2) * largeur, rng.uniform(0.5, 1.2) * hauteur
        elif sorte == 2:      # très allongée
            w, h = rng.uniform(0.3, 1.0) * largeur, rng.uniform(2, 12)
        elif sorte == 3:      # un pixel ou moins
            w, h = rng.uniform(0.05, 1.5, 2)
        else:
            w, h = rng.uniform(0.1, 0.8) * largeur, rng.uniform(0.1, 0.8) * hauteur
        cx, cy = rng.uniform(-0.1, 1.1) * largeur, rng.uniform(-0.1, 1.1) * hauteur   # peut déborder de l'image
        boite = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        if sorte == 4:        # coordonnées entières : les arrondis tombent sur des demi-pixels
            boite = [float(np.floor(v)) for v in boite]
        elif sorte == 5:      # collée à un coin
            boite = [0.0, 0.0, w, h] if i % 16 < 8 else [largeur - w, hauteur - h, float(largeur), float(hauteur)]
        elif sorte == 6 and i % 3 == 0:   # vide ou à l'envers : à refuser
            boite = [boite[2], boite[3], boite[0], boite[1]] if i % 2 else [cx, cy, cx, cy]
        boites.append(boite)
    return np.asarray(boites, dtype=np.float32)


def cas_synthetique(rng, numero):
    largeur, hauteur = [(320, 320), (512, 288), (96, 96), (240, 320), (33, 47)][numero % 5]
    # Bruit plus un dégradé : chaque pixel diffère de ses voisins, une erreur d'un pixel se voit
    y, x = np.mgrid[0:hauteur, 0:largeur]
    image = (rng.integers(0, 256, size=(hauteur, largeur, 3)) // 2 + (x + 2 * y)[..., None] % 128).astype(np.uint8)
    return {"nom": f"synthétique {numero} ({largeur}x{hauteur})", "image": image,
            "boites": boites_au_hasard(rng, largeur, hauteur, 24), "taille": [96, 128, 64, 31][numero % 4],
            "marge": [0.10, 0.0, 0.25, 0.10][numero % 4]}


def cas_images(rng):
    """Les images versionnées, réduites comme la carte les voit (carré central, 320 px), si Pillow est installé."""
    try:
        from PIL import Image
    except ImportError:
        return
    for chemin in sorted(paths.SAMPLES.glob("*.jpg"))[:6]:
        img = Image.open(chemin).convert("RGB")
        cote = min(img.size)
        gauche, haut = (img.width - cote) // 2, (img.height - cote) // 2
        vue = np.asarray(img.crop((gauche, haut, gauche + cote, haut + cote)).resize((320, 320), Image.BILINEAR))
        yield {"nom": chemin.name, "image": vue, "boites": boites_au_hasard(rng, 320, 320, 16), "taille": 96,
               "marge": 0.10}


def comparer(cas, dossier, bilan):
    obtenu, erreur = lancer_cpp(dossier, cas)
    if obtenu is None:
        print(f"ÉCART  {cas['nom']} : le binaire a échoué ({erreur})")
        return False
    hauteur, largeur = cas["image"].shape[:2]
    correct = True
    for boite, cpp in zip(cas["boites"], obtenu):
        ref = crop(cas["image"], boite, cas["taille"], cas["marge"])
        bilan["boîtes"] += 1
        if ref is None or cpp is None:
            bilan["boîtes refusées"] += ref is None
            if (ref is None) != (cpp is None):
                print(f"ÉCART  {cas['nom']}, boîte {boite} : refusée d'un seul côté")
                correct = False
            continue
        (imagette, rect), (imagette_cpp, rect_cpp) = ref, cpp
        cote = max(rect[2] - rect[0], rect[3] - rect[1])
        bilan["agrandissements" if cote < cas["taille"] else "réductions"] += 1
        bilan["carrés ramenés dans l'image"] += bool(boite[0] < 0 or boite[1] < 0 or boite[2] > largeur or boite[3] > hauteur)
        # Le carré de la carte est celui du jeu de données, à l'arrondi près
        attendu = square_crop_box(tuple(float(v) for v in boite), largeur, hauteur, float(np.float32(cas["marge"])))
        if max(abs(a - b) for a, b in zip(rect, attendu)) > 0.5 + 1e-9:
            print(f"ÉCART  {cas['nom']}, boîte {boite} : carré {rect}, square_crop_box donne {attendu}")
            correct = False
        if rect != rect_cpp:
            print(f"ÉCART  {cas['nom']}, boîte {boite} : carré {rect} en Python, {rect_cpp} en C++")
            correct = False
        elif not np.array_equal(imagette, imagette_cpp):
            ecart = np.abs(imagette.astype(int) - imagette_cpp.astype(int))
            print(f"ÉCART  {cas['nom']}, boîte {boite} : {int((ecart > 0).sum())} octets diffèrent, de {int(ecart.max())} au plus")
            correct = False
    return correct


def main():
    ap = argparse.ArgumentParser(description="Recadrage C++ (build hôte) comparé à la référence Python")
    ap.add_argument("--random-cases", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    compiler()
    rng = np.random.default_rng(args.seed)
    cas = [cas_synthetique(rng, i) for i in range(args.random_cases)] + list(cas_images(rng))
    bilan = {"boîtes": 0, "boîtes refusées": 0, "agrandissements": 0, "réductions": 0, "carrés ramenés dans l'image": 0}
    with tempfile.TemporaryDirectory() as tmp:
        resultats = [comparer(c, Path(tmp), bilan) for c in cas]
    print(f"{sum(resultats)}/{len(resultats)} cas passent")
    for nom, valeur in bilan.items():
        print(f"  {nom} : {valeur}")
    print("OK" if all(resultats) else "ÉCART entre le C++ et la référence Python")
    sys.exit(0 if all(resultats) else 1)


if __name__ == "__main__":
    main()
