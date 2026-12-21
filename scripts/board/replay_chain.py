#!/usr/bin/env python3
"""Rejoue des images de test dans le firmware ``cpp/pipeline_runner/`` qui tourne sur la carte, et note la chaîne
telle que le NPU l'exécute (cf. REQ-008 à REQ-017, REQ-020).

Le firmware n'est ni modifié ni reflashé. La J-Link pose un point d'arrêt matériel à l'entrée de ``run_chain``,
que la boucle caméra atteint une fois par image, juste après la capture. À chaque arrêt :
  1. le résultat de l'image précédente est relu dans ``g_chain`` ;
  2. l'image de test suivante est écrite à la place de celle de la caméra, dans le tampon RGB888 que ``run_chain``
     reçoit en argument (registre R0) ;
  3. le cœur repart : toute la chaîne s'exécute sur cette image, sur le NPU, et s'affiche sur le LCD.

Les images sont celles de ``scripts/classifier/fetch_test_frames.py``, vues comme sur la carte
(``mountain.preprocess.board_view``), et la note est celle de ``scripts/npu/sdk_eval_chain.py`` : un animal est
retrouvé si une détection « animal » recouvre la boîte de référence avec un IoU >= 0,5. Avec ``--reference``, le
résultat est comparé image par image à celui du modèle de référence TOSA (``chain.json``), après avoir vérifié
par leur empreinte que les deux évaluations portent sur les mêmes octets.

Avec ``--frames``, les images viennent d'un autre fichier. S'il porte des boîtes tracées à la main (``frames.jsonl``
de ``scripts/detector/fetch_camera_traps.py``, images sans animal comprises), la note est celle de
``scripts/detector/eval_camera_traps.py`` : rappel par boîte et fausses alarmes sur les images vides, et la
référence est le fichier écrit par ce script.

Ce que la J-Link écrit : la SRAM du tampon d'image (``loadbin … noreset``), et un point d'arrêt matériel
(``SetBP … H``), retiré à la fin. Rien n'est écrit en MRAM : le script refuse une adresse hors de la SRAM.
Demande J-Link Commander (``JLink.exe`` sous Windows, ``JLinkExe`` ailleurs) et ``arm-none-eabi-nm`` dans le PATH (``source scripts/board/env.sh``), et un firmware qui
garde le domaine de débogage sous tension (PIPELINE_KEEP_DEBUG).

    python scripts/board/replay_chain.py --build build/pipeline_runner_hp --dataset data/datasets/inat/faune \\
        --detector exports/npu/<détecteur> --classifier exports/npu/<classifieur> \\
        [--reference exports/npu/<classifieur>/chain.json] [--out artifacts/replay_chain.json]
"""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

from selftest_chain import decoder_resultat, disposition, symboles

from mountain import carte, chain
from mountain.preprocess import board_box, board_view

MRAM = 0x80000000   # début de la MRAM : aucune écriture au-delà
TEMPS = ("pretraitement_us", "detecteur_us", "decodage_us", "recadrage_us", "classifieur_us")


def session(device, commandes):
    """Exécute des commandes J-Link Commander ; renvoie la sortie découpée par commande : [(commande, texte)]."""
    with tempfile.NamedTemporaryFile("w", suffix=".jlink", delete=False) as f:
        f.write("\n".join(commandes) + "\nexit\n")
    try:
        sortie = carte.jlink(device, Path(f.name), quoi="rejeu d'images (replay_chain.py)").stdout
    finally:
        Path(f.name).unlink()
    blocs = re.split(r"^J-Link>", sortie, flags=re.MULTILINE)[1:]
    return [(b.split("\n", 1)[0].strip(), b) for b in blocs], sortie


def registres(texte):
    """Registres affichés par la commande ``regs`` : {"PC": …, "R0": …}."""
    return {nom: int(valeur, 16) for nom, valeur in re.findall(r"\b(PC|R\d+)\s*=\s*([0-9A-Fa-f]{8})", texte)}


def rejouer(device, arret, adresse_resultat, taille_resultat, vues, dossier, drain=None, tampons=None):
    """Une session J-Link : écrit chaque vue dans le tampon de la caméra et relit le résultat de la chaîne.

    Renvoie les octets de ``g_chain`` pour chaque vue. Le point d'arrêt est retiré et le cœur relancé à la fin,
    même si une image n'aboutit pas.
    """
    # Premier arrêt : relever l'adresse du tampon (R0) et contrôler que l'on est bien dans la boucle caméra (R2)
    sonde, brut = session(device, ["connect", "h", f"SetBP 0x{arret:08X} H", "g", "WaitHalt 5000", "regs",
                                   "ClrBP 1", "g"])
    lus = [registres(texte) for commande, texte in sonde if commande == "regs"]
    if not lus or lus[0].get("PC") != arret:
        sys.exit("le firmware n'atteint pas run_chain : la carte est-elle branchée, le firmware est-il celui de "
                 "--build, garde-t-il PD_DBSS ?\n" + brut[-1500:])
    tampon, resultat = lus[0]["R0"], lus[0]["R2"]
    if resultat != adresse_resultat:
        sys.exit(f"run_chain appelé avec un résultat en 0x{resultat:08X}, g_chain attendu en "
                 f"0x{adresse_resultat:08X}")
    octets = vues[0].nbytes
    cibles = sorted(tampons) if tampons else [tampon]   # double tampon : l'image est écrite dans les deux
    if tampon not in cibles:
        sys.exit(f"R0 = 0x{tampon:08X} n'est aucun des tampons attendus {[hex(c) for c in cibles]}")
    if any(c >= MRAM or c + octets > MRAM for c in cibles):
        sys.exit(f"tampon d'image hors de la SRAM ({[hex(c) for c in cibles]}), rien n'est écrit")
    print(f"point d'arrêt en 0x{arret:08X}, tampon d'image en 0x{tampon:08X} ({octets} octets)", flush=True)

    commandes = ["connect", "h", f"SetBP 0x{arret:08X} H", "g", "WaitHalt 5000", "regs"]
    if drain is not None:   # bi-cœur pipeliné : le HP rend g_chain complet (réponses du HE lues) avant chaque arrêt
        commandes += [f"w4 0x{drain:08X} 1"]
    for i, vue in enumerate(vues):
        (dossier / f"vue_{i}.bin").write_bytes(vue.tobytes())
        # noreset : sans cette option, loadbin réinitialise le cœur avant d'écrire
        commandes += [f"loadbin {dossier}/vue_{i}.bin, 0x{c:08X} noreset" for c in cibles]
        if i == 0:   # relecture de la première image écrite, dans chaque tampon
            commandes += [f"savebin {dossier}/relu_{k}.bin, 0x{c:08X}, 0x{octets:X}" for k, c in enumerate(cibles)]
        commandes += ["g", "WaitHalt 5000", "regs", f"savebin {dossier}/resultat_{i}.bin, 0x{adresse_resultat:08X}, "
                                                    f"0x{taille_resultat:X}"]
    commandes += ["ClrBP 1", "g"]
    blocs, brut = session(device, commandes)
    # Chaque arrêt doit être celui de la boucle caméra : même point d'arrêt, même résultat, même tampon
    arrets = [registres(texte) for commande, texte in blocs if commande == "regs"]
    bons = sum(lu.get("PC") == arret and lu.get("R2") == adresse_resultat and lu.get("R0") in cibles
               for lu in arrets)
    # double tampon : R0 change à chaque image (invariant I3)
    alterne = len(cibles) == 1 or all(a.get("R0") != b.get("R0") for a, b in zip(arrets, arrets[1:]))
    if len(arrets) != len(vues) + 1 or bons != len(arrets) or not alterne:
        sys.exit(f"{bons} arrêts dans la boucle caméra sur {len(vues) + 1} attendus"
                 f"{'' if alterne else ', R0 n alterne pas'} : session interrompue\n" + brut[-1500:])
    if any((dossier / f"relu_{k}.bin").read_bytes() != vues[0].tobytes() for k in range(len(cibles))):
        sys.exit("l'image relue dans le tampon n'est pas celle qui a été écrite")
    return [(dossier / f"resultat_{i}.bin").read_bytes() for i in range(len(vues))]


def memes_octets(lignes, par_image):
    """Les lignes dont la référence porte sur la même image, aux mêmes octets : [(ligne, référence)], et le nombre
    d'images dont l'empreinte diffère et de références sans empreinte."""
    communes = [(l, par_image[l["image"]]) for l in lignes if l["image"] in par_image]
    sans_empreinte = sum("empreinte_vue" not in r for _, r in communes)
    memes = [(l, r) for l, r in communes if r.get("empreinte_vue", l["empreinte_vue"]) == l["empreinte_vue"]]
    return memes, len(communes) - len(memes), sans_empreinte


def comparer(lignes, reference, conf):
    """Carte contre chain.json de sdk_eval_chain.py, image par image (un animal par image)."""
    communes, autres_octets, sans_empreinte = memes_octets(lignes, {l["image"]: l for l in reference["lignes"]})

    def retrouve(l):
        return l["iou"] >= chain.IOU_RETROUVE

    def part(condition, cote):
        return round(sum(condition(paire[cote]) for paire in communes) / max(1, len(communes)), 4)

    return {"detecteur_de_la_reference": reference.get("detecteur"), "images_comparees": len(communes),
            "images_aux_octets_differents": autres_octets, "references_sans_empreinte": sans_empreinte,
            "retrouve_par_les_deux": sum(retrouve(l) and retrouve(r) for l, r in communes),
            "retrouve_par_la_carte_seule": sum(retrouve(l) and not retrouve(r) for l, r in communes),
            "retrouve_par_la_reference_seule": sum(not retrouve(l) and retrouve(r) for l, r in communes),
            "retrouve_par_aucune": sum(not retrouve(l) and not retrouve(r) for l, r in communes),
            "meme_nombre_de_detections": sum(l["detections"] == r["detections"] for l, r in communes),
            "meme_espece_si_retrouve_par_les_deux": sum(l["chaine"] == r["chaine"] for l, r in communes
                                                        if retrouve(l) and retrouve(r)),
            "rappel_reference": part(retrouve, 1), "rappel_carte": part(retrouve, 0),
            "chaine_reference": part(lambda l: l["chaine"] == l["espece"], 1),
            "chaine_carte": part(lambda l: l["chaine"] == l["espece"], 0)}


def comparer_boites(lignes, reference, conf):
    """Carte contre le fichier de eval_camera_traps.py, au seuil de l'export : boîte par boîte, et image sans
    animal par image sans animal."""
    seuils = reference["lignes"]
    cle = next((s for s in seuils if abs(float(s) - conf) < 1e-6), None)
    if cle is None:
        sys.exit(f"la référence n'a pas le seuil {conf} : {sorted(seuils)}")
    communes, autres_octets, sans_empreinte = memes_octets(lignes, {l["image"]: l for l in seuils[cle]})
    boites = [(a is not None, b is not None) for l, r in communes for a, b in zip(l["retrouvees"], r["retrouvees"])]
    vides = [(l["animaux"] > 0, r["animaux"] > 0) for l, r in communes if not l["cotes_px"]]
    return {"modele_de_la_reference": reference.get("modele"), "seuil": conf, "images_comparees": len(communes),
            "images_aux_octets_differents": autres_octets, "references_sans_empreinte": sans_empreinte,
            "boites": len(boites), "retrouvee_par_les_deux": sum(a and b for a, b in boites),
            "retrouvee_par_la_carte_seule": sum(a and not b for a, b in boites),
            "retrouvee_par_la_reference_seule": sum(b and not a for a, b in boites),
            "images_sans_animal": len(vides), "alarme_des_deux": sum(a and b for a, b in vides),
            "alarme_de_la_carte_seule": sum(a and not b for a, b in vides),
            "alarme_de_la_reference_seule": sum(b and not a for a, b in vides)}


def main():
    ap = argparse.ArgumentParser(description="Rejoue des images de test dans le firmware de la chaîne, par la J-Link")
    ap.add_argument("--build", type=Path, required=True,
                    help="dossier de build du firmware flashé (pipeline_runner.axf)")
    ap.add_argument("--dataset", type=Path, required=True, help="jeu de build_dataset_inat.py, avec frames_test.jsonl")
    ap.add_argument("--detector", type=Path, required=True, help="dossier d'export du détecteur (model_io.json)")
    ap.add_argument("--classifier", type=Path, required=True, help="dossier d'export du classifieur")
    ap.add_argument("--axf", help="nom du .axf dans --build (défaut : pipeline_runner.axf ; bi-cœur : pipeline_dual_hp.axf)",
                    default="pipeline_runner.axf")
    ap.add_argument("--frames", type=Path, help="fichier des images à rejouer (défaut : <dataset>/frames_test.jsonl)")
    ap.add_argument("--reference", type=Path,
                    help="résultat de sdk_eval_chain.py (ou de eval_camera_traps.py) pour les mêmes exports")
    ap.add_argument("--max-per-class", type=int, help="images par espèce, au plus (défaut : toutes)")
    ap.add_argument("--batch", type=int, default=40, help="images par session J-Link")
    ap.add_argument("--device", default="AE722F80F55D5_HP", help="cible J-Link")
    ap.add_argument("--out", type=Path, help="fichier JSON du résultat (défaut : aucun)")
    args = ap.parse_args()

    det_io = json.loads((args.detector / "model_io.json").read_text(encoding="utf-8"))
    cls_io = json.loads((args.classifier / "model_io.json").read_text(encoding="utf-8"))
    taille = det_io["input"]["shape_nchw"][2]
    classes, especes = det_io["params"]["classes"], cls_io["params"]["classes"]

    table = symboles(args.build / args.axf)
    entrees = [adresse for nom, (adresse, _) in table.items() if "run_chain" in nom]
    if len(entrees) != 1 or "g_chain" not in table:
        sys.exit("run_chain ou g_chain introuvable dans " + args.axf)
    arret = entrees[0] & ~1   # sans le bit Thumb
    adresse_resultat, taille_resultat = table["g_chain"]
    nb, logits = disposition(taille_resultat - 28)

    fichier = args.frames or args.dataset / "frames_test.jsonl"
    images = [json.loads(l) for l in fichier.read_text(encoding="utf-8").splitlines()]
    annotees = bool(images) and "boites" in images[0]   # boîtes tracées à la main, images sans animal comprises
    if not annotees:
        images = [e for e in images if e["espece"] in especes]
    if args.max_per_class and not annotees:
        images = [e for espece in especes for e in [i for i in images if i["espece"] == espece][:args.max_per_class]]
    lignes, vues = [], []
    for e in images:
        if annotees:
            references = [board_box(b, e["largeur"], e["hauteur"], taille) for b in e["boites"]]
            if any(r is None for r in references):
                continue   # un animal sort du carré central
            vue, _ = board_view(args.dataset / e["image_entiere"], taille)
            ligne = {"image": e["image_entiere"], "categorie": e["categorie"], "espece": e["espece"],
                     "references": references}
        else:
            vue, reference = board_view(args.dataset / e["image_entiere"], taille, e["boite_entiere"])
            if reference is None:
                continue   # l'animal sort du carré central
            ligne = {"image": e["image_entiere"], "espece": e["espece"], "reference": reference,
                     "cote_px": round(max(reference[2] - reference[0], reference[3] - reference[1]), 1)}
        lignes.append({**ligne, "empreinte_vue": chain.empreinte_vue(vue)})
        vues.append(np.ascontiguousarray(vue))
    print(f"{len(lignes)} images de test ({len(images) - len(lignes)} écartées, hors champ), {nb} détections au "
          "plus", flush=True)

    for debut in range(0, len(vues), args.batch):
        with tempfile.TemporaryDirectory() as tmp:
            lus = rejouer(args.device, arret, adresse_resultat, taille_resultat, vues[debut:debut + args.batch],
                          Path(tmp), drain=table["g_dual_drain"][0] if "g_dual_drain" in table else None,
                          tampons=[table["rgb_image"][0] + 0xB0, table["g_dual_rgb_b"][0]]
                          if "g_dual_rgb_b" in table and "rgb_image" in table else None)
        for ligne, octets in zip(lignes[debut:], lus):
            carte = decoder_resultat(octets, 0, nb, logits)
            if carte["detections"] < 0:
                sys.exit(f"{ligne['image']} : le décodeur de la carte a renvoyé {carte['detections']}")
            resultats = [{"boite": carte["boites"][i, :4].tolist(), "score": float(carte["boites"][i, 4]),
                          "classe": classes[carte["classes"][i]],
                          "espece": especes[carte["especes"][i]] if carte["especes"][i] >= 0 else None,
                          "logits": carte["logits"][i, :len(especes)].tolist() if carte["especes"][i] >= 0 else None}
                         for i in range(carte["detections"])]
            if annotees:
                ligne.update(chain.noter_boites(resultats, ligne.pop("references")))
            else:
                ligne.update(chain.noter(resultats, ligne.pop("reference")))
            ligne.update({cle: int(carte[cle]) for cle in TEMPS})
        print(f"  {min(debut + args.batch, len(vues))}/{len(vues)}", flush=True)

    resultat = {"detecteur": args.detector.name, "classifieur": args.classifier.name, "taille": taille,
                "conf": det_io["params"]["conf_threshold"], "ecartees_hors_champ": len(images) - len(lignes),
                "classes_du_classifieur": list(especes)}
    if annotees:
        resultat.update({**chain.bilan_boites(lignes), "especes": chain.bilan_especes(lignes, especes)})
    else:
        resultat.update(chain.bilans(lignes, especes))
    avec_animal = [l for l in lignes if any(r["espece"] for r in l["resultats"])]
    resultat["temps_ms"] = {
        "detecteur": round(float(np.mean([l["detecteur_us"] for l in lignes])) / 1000, 2),
        "decodage": round(float(np.mean([l["decodage_us"] for l in lignes])) / 1000, 3),
        "recadrage_par_imagette": round(sum(l["recadrage_us"] for l in avec_animal) / 1000
                                        / max(1, sum(sum(r["espece"] is not None for r in l["resultats"])
                                                     for l in avec_animal)), 3),
        "classifieur_par_imagette": round(sum(l["classifieur_us"] for l in avec_animal) / 1000
                                          / max(1, sum(sum(r["espece"] is not None for r in l["resultats"])
                                                       for l in avec_animal)), 3)}

    if args.reference:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        resultat["contre_reference"] = (comparer_boites if annotees else comparer)(lignes, reference, resultat["conf"])
        resultat["contre_reference"]["reference"] = str(args.reference)
        if not annotees and (reference.get("detecteur") != args.detector.name
                             or reference.get("classifieur") != args.classifier.name):
            print("attention : la référence ne vient pas des mêmes exports", flush=True)

    print(json.dumps(resultat, indent=1, ensure_ascii=False), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**resultat, "lignes": lignes}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    with carte.verrou("rejeu d'images (replay_chain.py)"):
        main()
