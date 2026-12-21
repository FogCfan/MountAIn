#!/usr/bin/env python3
"""Compare le vote sur plusieurs images C++ du M55 à la référence Python (cf. REQ-014, REQ-015).

Le module de ``cpp/vote/`` est compilé pour l'hôte, puis chaque séquence d'images est traitée deux fois : par
``mountain.vote`` et par le binaire hôte. Après chaque image, les votes et tout l'état des pistes (active, box,
sum, weight, age, hits) doivent être identiques, octet pour octet : le cumul est en entiers et l'IoU en simple
précision des deux côtés, il n'y a pas de tolérance.

Séquences de 20 à 60 images, tirées au hasard avec une graine fixe. Chacune suit quelques animaux simulés et
croise un nombre de classes (1, 5, 10, 16), un réglage (seuil d'IoU, ``max_age``, ``keep`` de 0 à 256), une
agitation et une sorte de codes :

- pistes stables, avec du bruit sur la boîte d'une image à la suivante ;
- animaux qui disparaissent quelques images puis reviennent, avant comme après ``max_age`` ; images vides,
  seules ou en série ;
- plus de détections que de pistes (9 à 14 d'un coup), doublons dans une même image ;
- boîtes dégénérées : vides, à l'envers, démesurées, non finies ;
- boîtes placées pour que leur IoU avec une piste tombe sur le seuil, ou juste de part et d'autre ;
- codes ordinaires, codes extrêmes (−128 ou 127) tirés au hasard, ou codes extrêmes constants sur 60 images.

S'y ajoutent quelques séquences de 3000 images, aux animaux immobiles et aux codes extrêmes constants : les
cumuls y montent jusqu'à leur palier (``keep`` = 255 : weight = 65281) ou croissent sans oubli (``keep`` = 256).

Demande CMake et un compilateur C++ ; ni modèle ni Aidge.

    python tests/check_vote_cpp.py
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mountain import paths, vote

BINAIRE = paths.HOST_VOTE_BUILD / "host_vote"

TAILLE = 320   # côté de l'image du détecteur : l'échelle des boîtes tirées
CLASSES = [1, 5, 10, 16]
REGLAGES = [vote.Config(), vote.Config(iou_min=0.5, max_age=2, keep=128),
            vote.Config(iou_min=0.25, max_age=0, keep=255), vote.Config(iou_min=0.3, max_age=5, keep=256),
            vote.Config(iou_min=0.0, max_age=1, keep=0), vote.Config(iou_min=0.45, max_age=4, keep=224),
            vote.Config(iou_min=0.7, max_age=1, keep=192)]
AGITATIONS = [0.0, 0.5, 1.0]   # 0 : ni rafale, ni boîte dégénérée, ni doublon ; 1 : au plus fréquent
CODES = ["ordinaires", "extrêmes", "extrêmes constants"]
# Séquences longues : réglage et nombre de classes
LONGUES = [(vote.Config(max_age=0, keep=255), 16), (vote.Config(keep=256), 10), (vote.Config(keep=224), 5),
           (vote.Config(keep=1), 1)]
IMAGES_LONGUES = 3000

# Une piste dans la sortie de cpp/vote/host_test/host_vote.cpp
PISTE = np.dtype([("active", "<i4"), ("box", "<f4", 4), ("sum", "<i4", vote.MAX_CLASSES), ("weight", "<i4"),
                  ("age", "<i4"), ("hits", "<i4")])


def compiler():
    source = paths.CPP_VOTE / "host_test"
    for commande in (["cmake", "-S", str(source), "-B", str(paths.HOST_VOTE_BUILD)],
                     ["cmake", "--build", str(paths.HOST_VOTE_BUILD)]):
        resultat = subprocess.run(commande, capture_output=True, text=True)
        if resultat.returncode:
            sys.exit(f"échec de {' '.join(commande)} :\n{resultat.stdout}{resultat.stderr}")


def octets_votes(votes):
    return np.asarray(votes, dtype="<i4").reshape(-1, 4).tobytes()


def octets_etat(etat):
    """L'état de la référence, au format de la sortie du binaire hôte."""
    pistes = np.zeros(vote.MAX_TRACKS, dtype=PISTE)
    for champ in PISTE.names:
        pistes[champ] = getattr(etat, champ)
    return pistes.tobytes()


def lancer_cpp(dossier, sequence):
    """Écrit la séquence au format de cpp/vote/host_test/host_vote.cpp, lance le binaire et relit sa sortie.

    Renvoie, par image, les octets des votes et ceux de l'état.
    """
    reglage, entree, sortie = sequence["reglage"], dossier / "entree.bin", dossier / "sortie.bin"
    with open(entree, "wb") as f:
        f.write(struct.pack("<iiiif", sequence["classes"], len(sequence["images"]), reglage.max_age, reglage.keep,
                            reglage.iou_min))
        for boites, codes in sequence["images"]:
            f.write(struct.pack("<i", len(boites)))
            f.write(np.asarray(boites, dtype="<f4").tobytes())
            f.write(np.asarray(codes, dtype=np.int8).tobytes())
    resultat = subprocess.run([str(BINAIRE), str(entree), str(sortie)], capture_output=True, text=True)
    if resultat.returncode:
        return None, resultat.stderr.strip()
    donnees = sortie.read_bytes()
    if len(donnees) < 8 or struct.unpack_from("<2i", donnees) != (vote.MAX_TRACKS, vote.MAX_CLASSES):
        return None, "kMaxTracks ou kMaxClasses diffère de la référence Python"
    position, images = 8, []
    for boites, _ in sequence["images"]:
        fin_votes = position + 16 * len(boites)
        fin_etat = fin_votes + PISTE.itemsize * vote.MAX_TRACKS
        images.append((donnees[position:fin_votes], donnees[fin_votes:fin_etat]))
        position = fin_etat
    return (images, None) if position == len(donnees) else (None, "sortie de taille inattendue")


def nouvel_animal(rng, classes):
    """Un animal simulé : sa boîte, sa vitesse, son espèce. Un sur trois est immobile, à coordonnées entières et
    aux côtés multiples de 15 : une boîte décalée d'un tiers ou de trois cinquièmes de son côté a alors un IoU de
    0,5 ou de 0,25 exactement avec la sienne."""
    entier = rng.random() < 1 / 3
    if entier:
        largeur, hauteur = (float(v) for v in 15 * rng.integers(2, 9, 2))
        x, y = (float(v) for v in rng.integers(0, TAILLE - 120, 2))
    else:
        largeur, hauteur = rng.uniform(24, 120, 2)
        x, y = rng.uniform(-20, TAILLE - 60, 2)   # peut déborder de l'image
    constants = rng.choice([-128, 127], classes)
    if rng.random() < 0.5:   # une espèce au plus haut, les autres au plus bas : l'écart le plus grand possible
        constants[:] = -128
        constants[rng.integers(classes)] = 127
    return {"x": x, "y": y, "l": largeur, "h": hauteur, "vitesse": rng.normal(0, 3, 2) * (not entier),
            "entier": entier, "espece": int(rng.integers(classes)), "constants": constants, "absent": 0}


def codes_animal(rng, animal, classes, sorte):
    if sorte == "extrêmes constants":
        return animal["constants"]
    if sorte == "extrêmes":
        return rng.choice([-128, 127], classes)
    codes = rng.integers(-90, 30, classes)
    codes[animal["espece"]] = rng.integers(40, 128)
    if rng.random() < 0.15:   # une image où le classifieur se trompe nettement
        codes[rng.integers(classes)] = 127
    return codes


def boite_au_seuil(rng, boite, iou_min):
    """Boîte décalée de celle d'une piste pour que leur IoU tombe sur le seuil, ou juste de part et d'autre."""
    x1, y1, x2, y2 = (float(v) for v in boite)
    largeur, hauteur = x2 - x1, y2 - y1
    if not (np.isfinite([largeur, hauteur]).all() and largeur > 0 and hauteur > 0):
        return [x1, y1, x2, y2]
    ecart = rng.choice([0.0, 0.0, 0.0, 1e-6, -1e-6, 1e-4, -1e-4, 1e-2, -1e-2])
    cible = min(max(float(np.float32(iou_min)) * (1 + ecart), 0.0), 1.0)
    sens = rng.choice([-1.0, 1.0])
    if rng.random() < 0.5:   # décalage d de côté : IoU = (l − d) / (l + d)
        d = sens * largeur * (1 - cible) / (1 + cible)
        return [x1 + d, y1, x2 + d, y2]
    d = sens * hauteur * (1 - cible) / (1 + cible)
    return [x1, y1 + d, x2, y2 + d]


def boite_degeneree(rng):
    x, y = rng.uniform(0, TAILLE, 2)
    largeur, hauteur = rng.uniform(5, 80, 2)
    return [[x, y, x, y],                                   # vide
            [x + largeur, y + hauteur, x, y],               # à l'envers
            [x, y, x, y + hauteur],                         # de largeur nulle
            [x + largeur, y, x, y + hauteur],               # à l'envers en x seulement
            [x, y + hauteur, x + largeur, y],               # à l'envers en y seulement
            [-1e30, -1e30, 1e30, 1e30],                     # démesurée : son aire déborde la simple précision
            [x, y, np.inf, y + hauteur],                    # non finie
            [np.nan, y, x + largeur, y + hauteur]][rng.integers(8)]


def image_suivante(rng, scene, etat, sequence):
    """Détections de l'image suivante : ``(boîtes, codes, nombre de boîtes dégénérées)``.

    ``etat`` est l'état de la référence avant cette image : les boîtes au seuil sont placées d'après ses pistes.
    """
    classes, reglage, agitation = sequence["classes"], sequence["reglage"], sequence["agitation"]
    animaux = scene["animaux"]
    if len(animaux) < 6 and rng.random() < 0.2:
        animaux.append(nouvel_animal(rng, classes))
    if animaux and rng.random() < 0.03:
        animaux.pop(int(rng.integers(len(animaux))))
    vide = (np.zeros((0, 4), dtype=np.float32), np.zeros((0, classes), dtype=np.int8), 0)
    if scene["vides"] > 0:
        scene["vides"] -= 1
        return vide
    tirage = rng.random()
    if tirage < 0.10:
        if tirage < 0.04:   # série d'images vides, plus courte ou plus longue que max_age
            scene["vides"] = int(rng.integers(1, reglage.max_age + 3))
        return vide

    def au_hasard():
        return rng.integers(-128, 128, classes)

    detections, degenerees = [], 0
    for animal in animaux:
        if animal["absent"] > 0:
            animal["absent"] -= 1
            continue
        if rng.random() < 0.12:   # manque 1 à max_age + 3 images : sa piste l'attend, ou est abandonnée entre-temps
            animal["absent"] = int(rng.integers(0, reglage.max_age + 3))
            continue
        animal["x"] += animal["vitesse"][0]
        animal["y"] += animal["vitesse"][1]
        bruit = np.zeros(4) if animal["entier"] else rng.normal(0, 0.03, 4) * max(animal["l"], animal["h"])
        boite = np.array([animal["x"], animal["y"], animal["x"] + animal["l"], animal["y"] + animal["h"]]) + bruit
        detections.append((boite, codes_animal(rng, animal, classes, sequence["codes"])))
    if etat.active.any() and rng.random() < 0.35:
        piste = rng.choice(np.flatnonzero(etat.active))
        detections.append((boite_au_seuil(rng, etat.box[piste], reglage.iou_min), au_hasard()))
    if rng.random() < 0.10 * agitation:   # plus de détections que de pistes
        for _ in range(rng.integers(9, 15)):
            x, y = rng.uniform(0, TAILLE - 40, 2)
            largeur, hauteur = rng.uniform(10, 100, 2)
            detections.append(([x, y, x + largeur, y + hauteur], au_hasard()))
    if rng.random() < 0.15 * agitation:
        for _ in range(rng.integers(1, 4)):
            detections.append((boite_degeneree(rng), au_hasard()))
            degenerees += 1
    if detections and rng.random() < 0.12 * agitation:   # la même boîte deux fois dans l'image
        detections.append((detections[rng.integers(len(detections))][0], au_hasard()))
    ordre = rng.permutation(len(detections))
    boites = np.array([detections[i][0] for i in ordre], dtype=np.float32).reshape(-1, 4)
    codes = np.array([detections[i][1] for i in ordre], dtype=np.int8).reshape(-1, classes)
    return boites, codes, degenerees


def noter(bilan, avant, apres, reglage, boites, votes):
    """Ce que l'image a exercé, d'après l'état de la référence avant et après elle."""
    bilan["images"] += 1
    bilan["images vides"] += len(boites) == 0
    bilan["images de plus de détections que de pistes"] += len(boites) > vote.MAX_TRACKS
    bilan["détections"] += len(boites)
    seuil = np.float32(reglage.iou_min)
    for boite, resultat in zip(boites, votes):
        recouvrements = [vote.iou(avant.box[p], boite) for p in np.flatnonzero(avant.active)]
        bilan["IoU égal au seuil (non nul)"] += any(r == seuil > 0 for r in recouvrements)
        bilan["IoU à moins de 1e-5 du seuil, sans l'égaler"] += any(r != seuil and abs(float(r) - float(seuil)) < 1e-5
                                                                   for r in recouvrements)
        piste = resultat.track
        if piste < 0:
            bilan["détections sans piste"] += 1
        elif avant.active[piste] and apres.hits[piste] == avant.hits[piste] + 1:
            bilan["détections appariées"] += 1
            bilan["  dont après une absence"] += bool(avant.age[piste] > 0)
        else:
            bilan["pistes ouvertes"] += 1
            bilan["  dont à la place d'une autre"] += bool(avant.active[piste])
        bilan["votes de marge nulle"] += resultat.margin == 0
    bilan["pistes abandonnées"] += int((avant.active & ~apres.active).sum())
    bilan["plus grand |sum|"] = max(bilan["plus grand |sum|"], int(np.abs(apres.sum).max()))
    bilan["plus grand weight"] = max(bilan["plus grand weight"], int(apres.weight.max()))


def derouler(sequence, etat, boites, codes, bilan):
    """Passe une image dans la référence et garde ce qu'elle en attend : les octets des votes et ceux de l'état."""
    avant = etat.copy()
    votes = vote.update(etat, sequence["reglage"], boites, codes)
    noter(bilan, avant, etat, sequence["reglage"], boites, votes)
    sequence["images"].append((boites, codes))
    sequence["attendus"].append((octets_votes(votes), octets_etat(etat)))


def sequence_au_hasard(rng, numero, bilan):
    """Une séquence de 20 à 60 images, passée dans la référence au fur et à mesure qu'elle est tirée."""
    sequence = {"classes": CLASSES[numero % len(CLASSES)], "reglage": REGLAGES[numero % len(REGLAGES)],
                "agitation": AGITATIONS[numero % len(AGITATIONS)], "codes": CODES[numero // 3 % len(CODES)],
                "images": [], "attendus": []}
    reglage = sequence["reglage"]
    sequence["nom"] = (f"séquence {numero} ({sequence['classes']} classes, iou_min {reglage.iou_min}, "
                       f"max_age {reglage.max_age}, keep {reglage.keep}, codes {sequence['codes']})")
    longueur = 60 if sequence["codes"] == "extrêmes constants" else int(rng.integers(20, 61))
    scene = {"animaux": [nouvel_animal(rng, sequence["classes"]) for _ in range(rng.integers(1, 4))], "vides": 0}
    etat = vote.State()
    for _ in range(longueur):
        boites, codes, degenerees = image_suivante(rng, scene, etat, sequence)
        bilan["boîtes dégénérées"] += degenerees
        derouler(sequence, etat, boites, codes, bilan)
    return sequence


def sequence_longue(rng, numero, bilan):
    """Deux animaux immobiles aux codes extrêmes constants, sur ``IMAGES_LONGUES`` images."""
    reglage, classes = LONGUES[numero]
    sequence = {"classes": classes, "reglage": reglage, "images": [], "attendus": [],
                "nom": f"séquence longue {numero} ({classes} classes, keep {reglage.keep})"}
    boites = np.array([[20, 30, 110, 150], [180, 60, 300, 200]], dtype=np.float32)
    codes = np.full((2, classes), -128, dtype=np.int8)
    codes[0, rng.integers(classes)] = 127                # l'écart le plus grand possible entre deux classes
    codes[1] = rng.choice([-128, 127], classes)
    etat = vote.State()
    for _ in range(IMAGES_LONGUES):
        derouler(sequence, etat, boites, codes, bilan)
    return sequence


def decrire_ecart(attendu, obtenu):
    """Premier champ qui diffère entre la référence et le C++, pour une image."""
    votes, votes_cpp = (np.frombuffer(o[0], dtype="<i4").reshape(-1, 4) for o in (attendu, obtenu))
    for numero, (v, v_cpp) in enumerate(zip(votes, votes_cpp)):
        if not np.array_equal(v, v_cpp):
            return (f"vote de la détection {numero} (track, species, margin, weight) : {v.tolist()} en Python, "
                    f"{v_cpp.tolist()} en C++")
    pistes, pistes_cpp = (np.frombuffer(o[1], dtype=PISTE) for o in (attendu, obtenu))
    for numero in range(vote.MAX_TRACKS):
        for champ in PISTE.names:
            a, b = pistes[champ][numero], pistes_cpp[champ][numero]
            if np.asarray(a).tobytes() != np.asarray(b).tobytes():
                return f"piste {numero}, {champ} : {a.tolist()} en Python, {b.tolist()} en C++"
    return "octets différents"


def comparer(sequence, dossier):
    obtenu, erreur = lancer_cpp(dossier, sequence)
    if obtenu is None:
        print(f"ÉCART  {sequence['nom']} : le binaire a échoué ({erreur})")
        return False
    for numero, (attendu, lu) in enumerate(zip(sequence["attendus"], obtenu)):
        if attendu != lu:
            print(f"ÉCART  {sequence['nom']}, image {numero} : {decrire_ecart(attendu, lu)}")
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Vote sur plusieurs images C++ (build hôte) comparé à la référence Python")
    ap.add_argument("--sequences", type=int, default=len(CLASSES) * len(REGLAGES) * len(AGITATIONS),
                    help="nombre de séquences ; par défaut, une par combinaison de classes, de réglage et d'agitation")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    compiler()
    rng = np.random.default_rng(args.seed)
    bilan = {nom: 0 for nom in (
        "images", "images vides", "images de plus de détections que de pistes", "détections", "détections appariées",
        "  dont après une absence", "pistes ouvertes", "  dont à la place d'une autre", "détections sans piste",
        "pistes abandonnées", "boîtes dégénérées", "IoU égal au seuil (non nul)",
        "IoU à moins de 1e-5 du seuil, sans l'égaler", "votes de marge nulle", "plus grand |sum|", "plus grand weight")}
    sequences = [sequence_au_hasard(rng, i, bilan) for i in range(args.sequences)]
    sequences += [sequence_longue(rng, i, bilan) for i in range(len(LONGUES))]
    with tempfile.TemporaryDirectory() as tmp:
        resultats = [comparer(s, Path(tmp)) for s in sequences]
    print(f"{sum(resultats)}/{len(resultats)} séquences passent")
    for nom, valeur in bilan.items():
        print(f"  {nom} : {valeur}")
    print("OK" if all(resultats) else "ÉCART entre le C++ et la référence Python")
    sys.exit(0 if all(resultats) else 1)


if __name__ == "__main__":
    main()
