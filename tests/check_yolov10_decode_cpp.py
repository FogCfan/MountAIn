#!/usr/bin/env python3
"""Compare le décodeur YOLOv10 C++ du M55 à la référence Python (cf. REQ-008 à REQ-012).

Le décodeur de ``cpp/yolov10_decode/`` est compilé pour l'hôte, puis chaque cas est décodé deux fois : par
``mountain.yolov10_decode.decode`` sur les sorties déquantifiées, et par le binaire hôte sur les codes int8. Les
listes de détections doivent coïncider : même nombre, mêmes classes, même ordre, boîtes et scores aux arrondis près.

Deux sortes de cas :
  * synthétiques, tirés au hasard avec une graine fixe : grilles carrées ou non, une ou trois classes, échelles
    de quantification fines ou grossières, avec ou sans plancher, zéros décalés, groupes d'ancres voisines qui se
    recouvrent, scores à égalité, tampon de candidats saturé ;
  * réels, s'il y en a : les sorties int8 du détecteur quantifié sur quelques images
    (``scripts/npu/sdk_eval_detector.py --dump-cases``, fichier ``cases.npz`` de l'export).

Demande CMake et un compilateur C++ ; ni modèle ni Aidge.

    python tests/check_yolov10_decode_cpp.py [--cases exports/npu/<export>/cases.npz]
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mountain import config, paths
from mountain.yolov10_decode import REG_MAX, STRIDES, decode

BINAIRE = paths.HOST_YOLOV10_DECODE_BUILD / "host_yolov10_decode"
TOLERANCE_BOITE_PX = 1e-2
TOLERANCE_SCORE = 1e-5


def compiler():
    source = paths.CPP_YOLOV10_DECODE / "host_test"
    for commande in (["cmake", "-S", str(source), "-B", str(paths.HOST_YOLOV10_DECODE_BUILD)],
                     ["cmake", "--build", str(paths.HOST_YOLOV10_DECODE_BUILD)]):
        resultat = subprocess.run(commande, capture_output=True, text=True)
        if resultat.returncode:
            sys.exit(f"échec de {' '.join(commande)} :\n{resultat.stdout}{resultat.stderr}")


def ecrire_cas(chemin, cas):
    """Format lu par cpp/yolov10_decode/host_test/host_yolov10_decode.cpp."""
    with open(chemin, "wb") as f:
        f.write(struct.pack("<iiiifff", len(cas["echelles"]), cas["nb_classes"], cas["max_det"], cas["candidats"],
                            cas["conf"], cas["plancher"], -1.0 if cas["nms_iou"] is None else cas["nms_iou"]))
        for e in cas["echelles"]:
            hauteur, largeur = e["cls"].shape[:2]
            f.write(struct.pack("<iiiiiff", hauteur, largeur, e["pas"], e["zero_box"], e["zero_cls"],
                                e["echelle_box"], e["echelle_cls"]))
            f.write(np.ascontiguousarray(e["box"], dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(e["cls"], dtype=np.int8).tobytes())


def lancer_cpp(chemin):
    resultat = subprocess.run([str(BINAIRE), str(chemin)], capture_output=True, text=True)
    if resultat.returncode:
        return resultat.returncode, resultat.stderr.strip()
    lignes = [l.split() for l in resultat.stdout.splitlines() if l.strip()]
    return 0, np.array([[float(v) for v in l] for l in lignes], dtype=np.float64).reshape(-1, 6)


def reference(cas):
    """Déquantification comme sur la carte, (code - zéro) × échelle en simple précision, puis décodage Python."""
    sorties = {}
    for e in cas["echelles"]:
        sorties[f"box_p{e['pas']}"] = (e["box"].astype(np.float32) - e["zero_box"]) * np.float32(e["echelle_box"])
        sorties[f"cls_p{e['pas']}"] = (e["cls"].astype(np.float32) - e["zero_cls"]) * np.float32(e["echelle_cls"])
    return decode(sorties, conf=cas["conf"], max_det=cas["max_det"], cls_floor=cas["plancher"],
                  nms_iou=cas["nms_iou"], max_candidates=cas["candidats"])


def codes(valeurs, echelle, zero):
    return np.clip(np.round(valeurs / echelle) + zero, -128, 127).astype(np.int8)


def distribution(rng, distance):
    """Logits DFL d'un côté : un pic autour de la distance voulue, en cellules, plus du bruit."""
    return -1.5 * np.abs(np.arange(REG_MAX) - distance) + rng.normal(0.0, 0.3, REG_MAX)


def cas_synthetique(rng, numero):
    """Sorties int8 tirées au hasard, avec quelques animaux : chacun allume un groupe d'ancres voisines dont les
    boîtes se recouvrent, comme le fait le détecteur quantifié."""
    hauteur, largeur = [(320, 320), (288, 512), (256, 256), (480, 320)][numero % 4]
    nb_classes = 1 if numero % 5 == 4 else 3
    plancher = [8.0, 0.0, 4.0][numero % 3]
    grossier = numero % 2 == 0          # échelles des sorties de classe du détecteur réel : 0,13 à 2,4 logits
    echelles = []
    for niveau, pas in enumerate(STRIDES):
        h, w = hauteur // pas, largeur // pas
        echelle_cls = float(rng.uniform(1.5, 2.6) if grossier and niveau else rng.uniform(0.05, 0.25))
        echelle_box = float(rng.uniform(0.06, 0.10))
        # zéro décalé sur une partie des cas, pour ne pas tester que la quantification symétrique d'Aidge
        zero_cls = int(rng.integers(-20, 5)) if numero % 7 == 3 else 0
        zero_box = int(rng.integers(-10, 10)) if numero % 7 == 5 else 0
        logits = rng.normal(-12.0, 4.0, size=(h, w, nb_classes))                 # fond : très négatif
        box = np.stack([distribution(rng, rng.uniform(0, 15)) for _ in range(h * w * 4)]).reshape(h, w, 4 * REG_MAX)
        for _ in range(int(rng.integers(0, 4))):
            y, x, classe = int(rng.integers(h)), int(rng.integers(w)), int(rng.integers(nb_classes))
            cotes = rng.uniform(0.5, min(6.0, REG_MAX - 2), size=4)
            for dy, dx in [(0, 0), (0, 1), (1, 0), (1, 1)][:int(rng.integers(1, 5))]:
                yy, xx = min(y + dy, h - 1), min(x + dx, w - 1)
                logits[yy, xx, classe] = rng.uniform(-1.5, 5.0)                  # autour du seuil et au-dessus
                # l'ancre voisine vise le même animal : distances décalées d'une cellule
                voisin = np.clip(cotes + np.array([dx, dy, -dx, -dy]) + rng.normal(0, 0.15, 4), 0.2, REG_MAX - 1.2)
                box[yy, xx] = np.concatenate([distribution(rng, d) * 3.0 for d in voisin])
        sortie_cls = np.maximum(logits, -plancher) + plancher if plancher else logits
        echelles.append({"pas": pas, "box": codes(box, echelle_box, zero_box), "cls": codes(sortie_cls, echelle_cls, zero_cls),
                         "echelle_box": echelle_box, "echelle_cls": echelle_cls, "zero_box": zero_box, "zero_cls": zero_cls})
    return {"nom": f"synthétique {numero} ({largeur}x{hauteur}, {nb_classes} cl., plancher {plancher:g})",
            "echelles": echelles, "nb_classes": nb_classes, "plancher": plancher, "conf": 0.25,
            "nms_iou": [0.45, None, 0.45, 0.7][numero % 4], "max_det": [5, 20, 3][numero % 3],
            "candidats": [64, 4, 256][numero % 3]}


def cas_reels(chemin, post):
    """Sorties int8 du détecteur quantifié : un cas avec fusion et un sans, par image."""
    donnees = np.load(chemin)
    noms = [str(n) for n in donnees["noms"]]
    echelle = dict(zip(noms, (float(e) for e in donnees["echelles"])))
    nb_images = len(donnees[f"codes_{noms[0]}"])
    for i in range(nb_images):
        echelles = [{"pas": pas, "box": donnees[f"codes_box_p{pas}"][i], "cls": donnees[f"codes_cls_p{pas}"][i],
                     "echelle_box": echelle[f"box_p{pas}"], "echelle_cls": echelle[f"cls_p{pas}"],
                     "zero_box": 0, "zero_cls": 0} for pas in post["strides"]]
        for nms_iou in (post["iou_threshold"], None):
            yield {"nom": f"image {i}, {'fusion' if nms_iou else 'sans fusion'}", "echelles": echelles,
                   "nb_classes": echelles[0]["cls"].shape[-1], "plancher": float(donnees["plancher"]),
                   "conf": post["conf_threshold"], "nms_iou": nms_iou, "max_det": post["max_detections"],
                   "candidats": 64}


def comparer(cas, dossier, numero, bilan):
    ref = reference(cas)
    chemin = dossier / f"cas_{numero}.bin"
    ecrire_cas(chemin, cas)
    code, obtenu = lancer_cpp(chemin)
    if code:
        print(f"ÉCART  {cas['nom']} : le binaire a échoué ({obtenu})")
        return False
    if len(ref) != len(obtenu):
        print(f"ÉCART  {cas['nom']} : {len(ref)} détections en Python, {len(obtenu)} en C++")
        return False
    bilan["détections"] += len(ref)
    sans_fusion = decode_sans_fusion(cas)
    bilan["cas où la fusion écarte une boîte"] += cas["nms_iou"] is not None and len(sans_fusion) > len(ref)
    bilan["cas avec scores à égalité"] += len(set(np.round(ref[:, 4], 7))) < len(ref)
    if not len(ref):
        bilan["cas sans détection"] += 1
        return True
    ecart_boite = float(np.abs(ref[:, :4] - obtenu[:, :4]).max())
    ecart_score = float(np.abs(ref[:, 4] - obtenu[:, 4]).max())
    memes_classes = np.array_equal(ref[:, 5].astype(int), obtenu[:, 5].astype(int))
    bilan["écart de boîte maximal (px)"] = max(bilan["écart de boîte maximal (px)"], ecart_boite)
    bilan["écart de score maximal"] = max(bilan["écart de score maximal"], ecart_score)
    if ecart_boite > TOLERANCE_BOITE_PX or ecart_score > TOLERANCE_SCORE or not memes_classes:
        print(f"ÉCART  {cas['nom']} : boîtes {ecart_boite:.2e} px, scores {ecart_score:.2e}, "
              f"classes {'identiques' if memes_classes else 'DIFFÉRENTES'}")
        return False
    return True


def decode_sans_fusion(cas):
    return reference({**cas, "nms_iou": None, "max_det": 10 ** 6})


def erreurs_attendues(dossier):
    """Une échelle de quantification nulle (piège de l'export du SDK) doit être refusée, pas ignorée."""
    rng = np.random.default_rng(1)
    correct = True
    for niveau, champ in [(1, "echelle_cls"), (2, "echelle_box")]:
        cas = cas_synthetique(rng, 0)
        cas["echelles"][niveau][champ] = 0.0
        chemin = dossier / f"erreur_{niveau}.bin"
        ecrire_cas(chemin, cas)
        code, message = lancer_cpp(chemin)
        attendu = f"erreur {-2 - niveau}"
        if code != 1 or attendu not in str(message):
            print(f"ÉCART  échelle nulle ({champ}, échelle {niveau}) : attendu « {attendu} », obtenu {code} {message}")
            correct = False
    return correct


def main():
    ap = argparse.ArgumentParser(description="Décodeur YOLOv10 C++ (build hôte) comparé à la référence Python")
    ap.add_argument("--cases", type=Path, help="cases.npz d'un export (défaut : le plus récent sous exports/npu/)")
    ap.add_argument("--random-cases", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    compiler()
    post = config.detector()["postprocess"]
    rng = np.random.default_rng(args.seed)
    cas = [cas_synthetique(rng, i) for i in range(args.random_cases)]
    vide = cas_synthetique(rng, 0)              # image sans rien : le cas nominal le plus fréquent sur le terrain
    for e in vide["echelles"]:
        e["cls"][:] = -128 if vide["plancher"] == 0 else 0
    cas.append({**vide, "nom": "synthétique sans détection"})
    fichiers = [args.cases] if args.cases else sorted(paths.EXPORT_NPU.glob("*/cases.npz"), key=lambda p: p.stat().st_mtime)
    if fichiers:
        reels = list(cas_reels(fichiers[-1], post))
        print(f"{len(reels)} cas réels lus dans {fichiers[-1].relative_to(paths.ROOT) if fichiers[-1].is_relative_to(paths.ROOT) else fichiers[-1]}")
        cas += reels
    else:
        print("pas de cases.npz sous exports/npu/ : cas synthétiques seulement")

    bilan = {"détections": 0, "cas sans détection": 0, "cas où la fusion écarte une boîte": 0,
             "cas avec scores à égalité": 0, "écart de boîte maximal (px)": 0.0, "écart de score maximal": 0.0}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        resultats = [comparer(c, tmp, i, bilan) for i, c in enumerate(cas)]
        resultats.append(erreurs_attendues(tmp))
    print(f"{sum(resultats)}/{len(resultats)} contrôles passent ({len(cas)} cas, plus les erreurs attendues)")
    for nom, valeur in bilan.items():
        print(f"  {nom} : {valeur:.2e}" if isinstance(valeur, float) else f"  {nom} : {valeur}")
    print("OK" if all(resultats) else "ÉCART entre le C++ et la référence Python")
    sys.exit(0 if all(resultats) else 1)


if __name__ == "__main__":
    main()
