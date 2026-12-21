#!/usr/bin/env python3
"""Relit par la J-Link l'essai au démarrage du firmware ``cpp/pipeline_runner/`` et le compare à la référence de
l'hôte (cf. REQ-008 à REQ-015, REQ-020, REQ-023).

Le firmware, compilé avec ``-DPIPELINE_SELFTEST_IMAGE``, applique toute la chaîne à une image embarquée et garde
dans ``g_selftest`` les sorties brutes du détecteur, les détections, le carré et l'empreinte de chaque imagette,
les codes de sortie du classifieur et les temps. L'image et le résultat attendu viennent de
``scripts/npu/sdk_eval_chain.py --selftest-dir`` (modèle de référence TOSA des deux exports).

Quatre contrôles, étape par étape :
  1. NPU : sorties int8 du détecteur sur la carte, comparées à celles du modèle de référence TOSA ;
  2. décodeur : ``mountain.yolov10_decode`` appliqué aux sorties *de la carte* doit redonner ses détections ;
  3. recadrage : ``mountain.crop`` appliqué aux boîtes *de la carte* doit redonner ses carrés et ses imagettes
     (même empreinte) ;
  4. classifieur : espèces et codes de sortie de la carte, comparés à ceux de la référence quand l'imagette est
     la même.
Les contrôles 2 et 3 ne dépendent pas de l'accord du NPU avec la référence : ils valident le C++ compilé pour
le M55. S'y ajoutent les temps de l'essai et, avec ``--samples``, ceux de la boucle caméra.

Lecture seule : la J-Link lit la SRAM, rien n'est écrit sur la carte. Demande J-Link Commander (``JLink.exe`` sous Windows, ``JLinkExe`` ailleurs) et
``arm-none-eabi-nm`` dans le PATH (``source scripts/board/env.sh``), et que le firmware garde le domaine de
débogage sous tension (option PIPELINE_KEEP_DEBUG, activée par défaut).

    python scripts/board/selftest_chain.py --build build/pipeline_runner_hp --selftest exports/npu/<essai> \\
        --detector exports/npu/<détecteur> --classifier exports/npu/<classifieur> [--samples 10]
"""

import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mountain import carte, chain
from mountain.crop import resize_bilinear, square_rect
from mountain.yolov10_decode import STRIDES

MAGIC = 0x5E1F7E57
EN_TETE = 9          # mots avant les détections : magic, outputs_bytes, puis 7 mots de ChainResult
FIXE = 52            # octets par détection, hors codes du classifieur : Detection 24, Species 8, Rect 16, empreinte 4
# Codes du classifieur gardés par détection (kLogitsKept du firmware) : 8 jusqu'au 2026-12-08, 16 depuis, pour
# les dix espèces. Les deux se relisent : la taille de la structure dit lequel c'est.
LOGITS_POSSIBLES = (8, 16)


def disposition(octets):
    """(nombre de détections, codes gardés par détection), d'après la taille des tableaux par détection."""
    for logits in LOGITS_POSSIBLES:
        if octets > 0 and octets % (FIXE + logits) == 0:
            return octets // (FIXE + logits), logits
    sys.exit(f"structure de résultat de {octets} octets par détections : disposition inconnue de ce script")


def symboles(axf):
    """Adresse et taille des variables globales du firmware, d'après ``arm-none-eabi-nm -S``."""
    sortie = subprocess.run(["arm-none-eabi-nm", "-S", "--defined-only", str(axf)], capture_output=True, text=True,
                            check=True).stdout
    table = {}
    for ligne in sortie.splitlines():
        champs = ligne.split()
        if len(champs) == 4:
            table[champs[3]] = (int(champs[0], 16), int(champs[1], 16))
    return table


def lire(device, zones, repetitions=1, pause_ms=0):
    """Une session J-Link : ``zones`` = [(nom, adresse, taille)], lues ``repetitions`` fois. Renvoie une liste
    de dictionnaires nom -> octets."""
    with tempfile.TemporaryDirectory() as tmp:
        commandes = ["connect"]
        for r in range(repetitions):
            commandes += [f"savebin {tmp}/{nom}_{r}.bin, 0x{adresse:08X}, 0x{taille:X}" for nom, adresse, taille in zones]
            if pause_ms and r + 1 < repetitions:
                commandes.append(f"Sleep {pause_ms}")
        commandes.append("exit")
        script = Path(tmp) / "lecture.jlink"
        script.write_text("\n".join(commandes) + "\n")
        resultat = carte.jlink(device, script, quoi="lecture J-Link (selftest_chain.py)")
        lectures = []
        for r in range(repetitions):
            fichiers = {nom: Path(tmp) / f"{nom}_{r}.bin" for nom, _, _ in zones}
            if not all(f.exists() and f.stat().st_size == taille for f, (_, _, taille) in zip(fichiers.values(), zones)):
                sys.exit("lecture J-Link incomplète : la carte est-elle branchée, le firmware garde-t-il PD_DBSS ?\n"
                         + resultat.stdout[-1500:])
            lectures.append({nom: f.read_bytes() for nom, f in fichiers.items()})
        return lectures


def decoder_resultat(octets, decalage, nb, logits):
    """ChainResult du firmware (cpp/pipeline_runner/main.cpp), à partir de ``decalage``."""
    detections, classees, pre, det, dec, rec, cla = struct.unpack_from("<2i5I", octets, decalage)
    position = decalage + 28
    r = {"detections": detections, "classees": classees, "pretraitement_us": pre, "detecteur_us": det,
         "decodage_us": dec, "recadrage_us": rec, "classifieur_us": cla}
    r["boites"] = np.frombuffer(octets, dtype="<f4", count=nb * 6, offset=position).reshape(nb, 6)[:, :5].copy()
    r["classes"] = np.frombuffer(octets, dtype="<i4", count=nb * 6, offset=position).reshape(nb, 6)[:, 5].copy()
    position += nb * 24
    r["especes"] = np.frombuffer(octets, dtype="<i4", count=nb * 2, offset=position).reshape(nb, 2)[:, 0].copy()
    r["scores_especes"] = np.frombuffer(octets, dtype="<f4", count=nb * 2, offset=position).reshape(nb, 2)[:, 1].copy()
    position += nb * 8
    r["carres"] = np.frombuffer(octets, dtype="<i4", count=nb * 4, offset=position).reshape(nb, 4).copy()
    position += nb * 16
    r["empreintes"] = np.frombuffer(octets, dtype="<u4", count=nb, offset=position).copy()
    position += nb * 4
    r["logits"] = np.frombuffer(octets, dtype=np.int8, count=nb * logits, offset=position).reshape(nb, logits).copy()
    return r


def sorties_par_forme(octets, taille, nb_classes):
    """Sorties int8 dans l'ordre du firmware (par échelle, boîtes puis classes, NHWC) -> {(grille, canaux): tableau}."""
    tableaux, position = {}, 0
    for pas in STRIDES:
        grille = taille // pas
        for canaux in (64, nb_classes):
            n = grille * grille * canaux
            tableaux[(grille, canaux)] = np.frombuffer(octets, dtype=np.int8, count=n, offset=position).reshape(grille, grille, canaux)
            position += n
    if position != len(octets):
        sys.exit(f"sorties du détecteur : {len(octets)} octets, {position} attendus")
    return tableaux


def main():
    ap = argparse.ArgumentParser(description="Essai au démarrage de la chaîne, relu par la J-Link et comparé à l'hôte")
    ap.add_argument("--build", type=Path, required=True, help="dossier de build du firmware (pipeline_runner.axf)")
    ap.add_argument("--selftest", type=Path, required=True, help="dossier de sdk_eval_chain.py --selftest-dir")
    ap.add_argument("--detector", type=Path, required=True, help="dossier d'export du détecteur (model_io.json)")
    ap.add_argument("--classifier", type=Path, required=True, help="dossier d'export du classifieur")
    ap.add_argument("--device", default="AE722F80F55D5_HP", help="cible J-Link")
    ap.add_argument("--samples", type=int, default=0, help="lectures des mesures de la boucle caméra, une par seconde")
    ap.add_argument("--dumps", type=Path, help="dossier où garder les lectures brutes ; s'il les contient déjà, "
                                               "la comparaison est rejouée sans la carte")
    args = ap.parse_args()

    det_io = json.loads((args.detector / "model_io.json").read_text(encoding="utf-8"))
    cls_io = json.loads((args.classifier / "model_io.json").read_text(encoding="utf-8"))
    attendu = json.loads((args.selftest / "selftest.json").read_text(encoding="utf-8"))
    taille, taille_imagette = attendu["taille"], cls_io["input"]["shape_nchw"][2]
    image = np.frombuffer((args.selftest / f"selftest_{taille}.rgb").read_bytes(), dtype=np.uint8).reshape(taille, taille, 3)
    classes, especes = det_io["params"]["classes"], cls_io["params"]["classes"]

    table = symboles(args.build / "pipeline_runner.axf")
    if "g_selftest" not in table:
        sys.exit("ce firmware n'a pas d'essai au démarrage : le compiler avec -DPIPELINE_SELFTEST_IMAGE=<image>")
    if ("g_classifier_flip" in table) != bool(attendu.get("miroir", False)):
        sys.exit("le firmware et la référence ne classent pas l'imagette de la même façon : -DPIPELINE_FLIP=ON va "
                 "avec sdk_eval_chain.py --miroir")
    nb, logits = disposition(table["g_selftest"][1] - 4 * EN_TETE)
    rejoue = bool(args.dumps) and all((args.dumps / f"{nom}.bin").exists() for nom in ("selftest", "sorties"))
    if rejoue:
        lu = {nom: (args.dumps / f"{nom}.bin").read_bytes() for nom in ("selftest", "sorties")}
    else:
        lu = lire(args.device, [("selftest", *table["g_selftest"]), ("sorties", *table["g_selftest_outputs"])])[0]
        if args.dumps:
            args.dumps.mkdir(parents=True, exist_ok=True)
            for nom, octets in lu.items():
                (args.dumps / f"{nom}.bin").write_bytes(octets)
    magic, octets_sorties = struct.unpack_from("<2I", lu["selftest"], 0)
    if magic != MAGIC:
        sys.exit(f"l'essai n'a pas été mené à son terme (repère 0x{magic:08X}) : le firmware a-t-il démarré ?")
    carte = decoder_resultat(lu["selftest"], 8, nb, logits)
    print(f"Essai sur {attendu['image']} ({attendu['espece']}), {nb} détections au plus")
    correct = True

    # 1. NPU contre modèle de référence TOSA
    sorties_carte = sorties_par_forme(lu["sorties"], taille, len(classes))
    sorties_tosa = sorties_par_forme((args.selftest / "selftest_outputs.bin").read_bytes(), taille, len(classes))
    print("1. Sorties du détecteur, carte contre modèle de référence TOSA :")
    identiques = True
    for forme, c in sorties_carte.items():
        ecart = np.abs(c.astype(np.int32) - sorties_tosa[forme].astype(np.int32))
        identiques &= not ecart.any()
        print(f"   {forme[0]:>2} x {forme[0]:<2} x {forme[1]:<2} : {100 * float((ecart > 0).mean()):6.3f} % des codes "
              f"diffèrent, écart moyen {float(ecart.mean()):.4f}, maximal {int(ecart.max())}")
    print("   " + ("identiques au code près" if identiques else "différentes : voir les écarts ci-dessus"))

    # 2. Décodeur C++ de la carte contre la référence Python, sur les sorties de la carte
    ordre = [sorties_carte[(s["shape_nchw"][2], s["shape_nchw"][1])] for s in det_io["outputs"]]
    ref = chain.decode_detections(ordre, det_io, taille, nb)
    n = max(carte["detections"], 0)
    accord = len(ref) == n and np.array_equal(ref[:, 5].astype(int), carte["classes"][:n])
    ecart_boite = float(np.abs(ref[:, :4] - carte["boites"][:n, :4]).max()) if accord and n else 0.0
    ecart_score = float(np.abs(ref[:, 4] - carte["boites"][:n, 4]).max()) if accord and n else 0.0
    accord = accord and ecart_boite <= 1e-2 and ecart_score <= 1e-5
    correct &= accord
    print(f"2. Décodeur : {n} détection(s) sur la carte, {len(ref)} pour la référence ; écart de boîte "
          f"{ecart_boite:.1e} px, de score {ecart_score:.1e} -> {'OK' if accord else 'ÉCART'}")

    # 3. Recadrage C++ de la carte contre la référence Python, sur les boîtes de la carte
    marge = cls_io["params"]["crop_margin"]
    for i in range(n):
        if carte["classes"][i] != classes.index(chain.ANIMAL):
            continue
        carre = square_rect(carte["boites"][i, :4], taille, taille, marge)
        if carre is None:
            accord = carte["especes"][i] < 0
            print(f"3. Recadrage {i} : boîte vide -> {'OK' if accord else 'ÉCART'}")
        else:
            empreinte = chain.fnv1a(resize_bilinear(image, carre, taille_imagette).tobytes())
            accord = tuple(carte["carres"][i]) == carre and int(carte["empreintes"][i]) == empreinte
            print(f"3. Recadrage {i} : carré {tuple(int(v) for v in carte['carres'][i])} sur la carte, {carre} pour la "
                  f"référence ; empreinte {'identique' if int(carte['empreintes'][i]) == empreinte else 'DIFFÉRENTE'}"
                  f" -> {'OK' if accord else 'ÉCART'}")
        correct &= accord

    # 4. Espèces, comparées à la chaîne de référence (TOSA de bout en bout)
    print("4. Détections et espèces, carte | référence TOSA :")
    for i in range(max(n, len(attendu["detections"]))):
        gauche = droite = "-"
        if i < n:
            x1, y1, x2, y2, score = carte["boites"][i]
            gauche = f"{classes[carte['classes'][i]]} {score:.3f} [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]"
            if carte["especes"][i] >= 0:
                gauche += f" {especes[carte['especes'][i]]} {carte['scores_especes'][i]:.3f}"
        if i < len(attendu["detections"]):
            a = attendu["detections"][i]
            droite = f"{a['classe']} {a['score']:.3f} [{', '.join(f'{v:.1f}' for v in a['boite'])}]"
            if a["espece"]:
                droite += f" {a['espece']} {a['score_espece']:.3f}"
        print(f"   {i} : {gauche}  |  {droite}")
        if i < n and i < len(attendu["detections"]) and carte["especes"][i] >= 0 and attendu["detections"][i]["espece"]:
            a = attendu["detections"][i]
            meme_imagette = int(carte["empreintes"][i]) == a.get("empreinte")
            codes = carte["logits"][i, :min(logits, len(especes))]
            ecart = int(np.abs(codes.astype(int) - np.array(a["logits"][:len(codes)])).max())
            meme_espece = especes[carte["especes"][i]] == a["espece"]
            print(f"       imagette {'identique' if meme_imagette else 'différente'} ; codes du classifieur "
                  f"{codes.tolist()} | {a['logits'][:len(codes)]}, écart maximal {ecart} ; "
                  f"espèce {'identique' if meme_espece else 'DIFFÉRENTE'}")
            if meme_imagette:
                correct &= meme_espece

    print(f"Temps de l'essai sur la carte : prétraitement {carte['pretraitement_us'] / 1000:.2f} ms, détecteur "
          f"{carte['detecteur_us'] / 1000:.2f} ms, décodage {carte['decodage_us'] / 1000:.3f} ms, "
          f"{carte['classees']} imagette(s) : recadrage {carte['recadrage_us'] / 1000:.3f} ms, classifieur "
          f"{carte['classifieur_us'] / 1000:.3f} ms")

    if args.samples and not rejoue:
        zones = [("stats", *table["g_stats"]), ("chaine", table["g_chain"][0], 28)]
        print("Boucle caméra (image, caméra ms, affichage ms, tour ms, img/s | détections, classées, détecteur ms, "
              "décodage ms, recadrage ms, classifieur ms) :")
        for lecture in lire(args.device, zones, args.samples, 1000):
            image_no, camera, affichage, tour, fps, arene_det, arene_cls = struct.unpack("<7I", lecture["stats"])
            detections, classees, _, det, dec, rec, cla = struct.unpack("<2i5I", lecture["chaine"])
            print(f"   {image_no:6d} {camera:3d} {affichage:3d} {tour:4d} {fps / 10:5.1f} | {detections:2d} {classees:2d} "
                  f"{det / 1000:6.2f} {dec / 1000:6.3f} {rec / 1000:6.3f} {cla / 1000:6.3f}")
        print(f"Arènes TFLM occupées : détecteur {arene_det} octets, classifieur {arene_cls} octets")

    print("OK" if correct else "ÉCART entre la carte et la référence")
    sys.exit(0 if correct else 1)


if __name__ == "__main__":
    with carte.verrou("essai au démarrage (selftest_chain.py)"):
        main()
