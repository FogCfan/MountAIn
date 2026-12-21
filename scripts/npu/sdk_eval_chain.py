#!/usr/bin/env python3
# Évalue la chaîne détecteur + classifieur de bout en bout, en int8, sur des images entières de l'ensemble de test
# (cf. REQ-013 à REQ-017), et prépare l'image d'essai du firmware cpp/pipeline_runner/.
#
# Entrées : les deux dossiers d'export (model.tosa, model_io.json) et les images de
# scripts/classifier/fetch_test_frames.py, que le classifieur n'a jamais vues. Les deux modèles int8 sont exécutés
# par le modèle de référence TOSA sur le fichier exporté, celui que Vela compile pour le NPU ; la chaîne est
# mountain.chain, référence du firmware. Chaque image porte la boîte du détecteur flottant à 640 px : un animal
# est « retrouvé » si une détection de classe animal recouvre cette boîte avec un IoU >= 0,5.
#
# Trois mesures du classifieur par image, pour séparer les causes d'erreur :
#   origine    image d'origine, boîte de référence, réduction de Pillow : les conditions de son évaluation seule ;
#   vue        image vue par la carte (carré central réduit à l'entrée du détecteur), boîte de référence,
#              recadrage de la carte (mountain.crop) : ce que coûte la résolution ;
#   chaine     même image, boîte du détecteur int8 : la chaîne complète. Une image compte comme réussie si
#              l'animal est retrouvé et que son espèce est la bonne.
#
# Avec --miroir, la chaîne classe aussi chaque imagette retournée gauche-droite (firmware compilé avec
# -DPIPELINE_FLIP=ON, mountain.chain.codes_avec_miroir) ; le bilan sans le miroir est donné à côté, sur les mêmes
# détections.
#
# Ce script n'importe pas Aidge : le modèle de référence TOSA se bloque dans un processus qui s'en est servi.
# À lancer dans l'image docker/aidge/ :
#   python scripts/npu/sdk_eval_chain.py --detector exports/npu/<détecteur> --classifier exports/npu/<classifieur> \
#       --dataset data/datasets/inat/faune [--selftest-dir exports/npu/selftest]
import argparse
import hashlib
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import tosa_reference_model

from mountain import chain
from mountain.crop import crop
from mountain.preprocess import board_view, classifier_crop_input
from mountain.yolov10_decode import STRIDES
from mountain import paths

_CACHE_DEFAUT = paths.ARTIFACTS / "cache_tosa"


class ModeleTosa:
    """Un export du SDK exécuté par le modèle de référence TOSA : codes int8 NHWC en entrée et en sortie."""

    def __init__(self, dossier, cache=None):
        self.dossier = Path(dossier)
        self.tosa = (self.dossier / "model.tosa").read_bytes()
        # Cache exact des sorties : clé = empreinte du modèle + empreinte des codes d'entrée. Le modèle de
        # référence TOSA est déterministe, donc un résultat en cache est identique à un recalcul.
        self.cache = Path(cache) if cache else None
        self.empreinte = hashlib.sha1(self.tosa).hexdigest()[:16]
        self.io = json.loads((self.dossier / "model_io.json").read_text(encoding="utf-8"))

    def __call__(self, codes):
        codes = np.ascontiguousarray(codes)
        fichier = None
        if self.cache:
            cle = hashlib.sha1(codes.tobytes() + str(codes.shape).encode()).hexdigest()[:20]
            fichier = self.cache / f"{self.empreinte}_{cle}.npz"
            if fichier.exists():
                try:
                    with np.load(fichier) as z:
                        return [z[f"s{k}"] for k in range(len(z.files))]
                except Exception:
                    pass   # fichier tronqué par un arrêt : recalculer
        sorties, statut = tosa_reference_model.run(self.tosa, [codes], verbosity="LOW")
        if statut.name != "TOSA_VALID":
            raise RuntimeError(f"modèle de référence TOSA : {statut.name}")
        sorties = [np.asarray(s) for s in sorties]
        if fichier is not None:
            self.cache.mkdir(parents=True, exist_ok=True)
            tmp = fichier.with_name(f"{fichier.stem}.{multiprocessing.current_process().pid}.tmp.npz")
            np.savez(tmp, **{f"s{k}": a for k, a in enumerate(sorties)})
            tmp.replace(fichier)
        return sorties


def ecrire_essai(dossier, entree, vue, brutes, resultats, detecteur, classifieur, miroir):
    """Image d'essai du firmware : la vue en RGB888 brut, les sorties int8 du détecteur dans l'ordre du firmware
    (par échelle, boîtes puis classes, NHWC), et le résultat attendu de la chaîne."""
    dossier.mkdir(parents=True, exist_ok=True)
    taille = vue.shape[0]
    (dossier / f"selftest_{taille}.rgb").write_bytes(vue.tobytes())
    par_forme = {s.shape[-3:]: s for s in brutes}
    with open(dossier / "selftest_outputs.bin", "wb") as f:
        for pas in STRIDES:
            cote = taille // pas
            for canaux in (64, len(detecteur.io["params"]["classes"])):
                f.write(np.ascontiguousarray(par_forme[(cote, cote, canaux)], dtype=np.int8).tobytes())
    attendu = {"image": entree["image_entiere"], "espece": entree["espece"], "attribution": entree["attribution"],
               "licence": entree["licence"], "taille": taille, "detecteur": detecteur.dossier.name,
               "classifieur": classifieur.dossier.name, "miroir": miroir, "detections": resultats}
    (dossier / "selftest.json").write_text(json.dumps(attendu, indent=1, ensure_ascii=False), encoding="utf-8")


_CTX = {}


def _init_worker(argsdict):
    # Processus fils (spawn sous Windows) : recharge les modèles.
    global _CTX
    args = argparse.Namespace(**argsdict)
    detecteur, classifieur = ModeleTosa(args.detector, args.cache_dir), ModeleTosa(args.classifier, args.cache_dir)
    if args.conf is not None:
        detecteur.io["params"]["conf_threshold"] = args.conf
    especes = classifieur.io["params"]["classes"]
    images = [json.loads(l) for l in (args.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines()]
    images = [e for e in images if e["espece"] in especes]
    if args.max_per_class:
        images = [e for espece in especes for e in [i for i in images if i["espece"] == espece][:args.max_per_class]]
    _CTX = dict(args=args, detecteur=detecteur, classifieur=classifieur, especes=especes,
                marge=classifieur.io["params"]["crop_margin"], taille=detecteur.io["input"]["shape_nchw"][2],
                taille_imagette=classifieur.io["input"]["shape_nchw"][2], images=images)


def _traiter(i, avec_essai=False):
    """Une image : (ligne, note) ou None si l'animal sort du carré central ; avec_essai ajoute de quoi écrire
    l'image d'essai."""
    c = _CTX
    args, detecteur, classifieur = c["args"], c["detecteur"], c["classifieur"]
    especes, marge, taille, taille_imagette, e = c["especes"], c["marge"], c["taille"], c["taille_imagette"], c["images"][i]

    def espece_de(codes_imagette):
        return especes[chain.best_species(classifieur(codes_imagette)[0], classifieur.io["outputs"][0]["dequantize_scale"])[0]]

    chemin = args.dataset / e["image_entiere"]
    vue, reference = board_view(chemin, taille, e["boite_entiere"])
    if reference is None:
        return None   # l'animal sort du carré central
    ligne = {"image": e["image_entiere"], "espece": e["espece"],
             "cote_px": round(max(reference[2] - reference[0], reference[3] - reference[1]), 1)}
    # origine : les conditions de l'évaluation du classifieur seul
    x = classifier_crop_input(chemin, tuple(e["boite_entiere"]), taille_imagette, marge)
    ligne["origine"] = espece_de(np.round(x * 127.0).astype(np.int8).transpose(0, 2, 3, 1))
    # vue : la boîte de référence dans l'image que voit la carte
    ligne["vue"] = espece_de(chain.image_codes(crop(vue, reference, taille_imagette, marge)[0], classifieur.io))
    # chaine : tout le firmware
    resultats, brutes = chain.run(vue, detecteur, lambda c_: classifieur(c_)[0], detecteur.io, classifieur.io,
                                  empreintes=args.selftest_dir is not None, miroir=args.miroir)
    ligne["empreinte_vue"] = chain.empreinte_vue(vue)
    ligne.update(chain.noter(resultats, reference))
    if args.miroir:   # la même chaîne sans le miroir, sur les mêmes détections
        simples = chain.classify_detections(vue, chain.decode_detections(brutes, detecteur.io, taille),
                                            lambda c_: classifieur(c_)[0], detecteur.io, classifieur.io)
        ligne["chaine_sans_miroir"] = chain.noter(simples, reference)["chaine"]
    note = (ligne["chaine"] == e["espece"], sum(r["espece"] is not None for r in resultats))
    return (ligne, note, (note, e, vue, brutes, resultats)) if avec_essai else (ligne, note)


def main():
    ap = argparse.ArgumentParser(description="Chaîne détecteur + classifieur en int8, de bout en bout")
    ap.add_argument("--detector", type=Path, required=True, help="dossier d'export du détecteur")
    ap.add_argument("--classifier", type=Path, required=True, help="dossier d'export du classifieur")
    ap.add_argument("--dataset", type=Path, required=True, help="jeu de build_dataset_inat.py, avec frames_test.jsonl")
    ap.add_argument("--max-per-class", type=int, help="images par espèce, au plus (défaut : toutes)")
    ap.add_argument("--conf", type=float, help="seuil de confiance du décodeur (défaut : celui de l'export)")
    ap.add_argument("--out", type=Path, help="défaut : <classifier>/chain.json")
    ap.add_argument("--jobs", type=int, default=1, help="processus en parallèle (un cœur chacun)")
    ap.add_argument("--cache-dir", type=Path, default=_CACHE_DEFAUT,
                    help="cache exact des sorties du modèle de référence TOSA (défaut : artifacts/cache_tosa, partagé)")
    ap.add_argument("--no-cache", action="store_true", help="ne lit ni n'écrit le cache")
    ap.add_argument("--selftest-dir", type=Path, help="écrit ici l'image d'essai du firmware et son résultat attendu")
    ap.add_argument("--miroir", action="store_true",
                    help="classe aussi l'imagette retournée gauche-droite, comme le firmware -DPIPELINE_FLIP=ON")
    args = ap.parse_args()
    if args.no_cache:
        args.cache_dir = None

    global _CTX
    cache = args.cache_dir
    detecteur, classifieur = ModeleTosa(args.detector, cache), ModeleTosa(args.classifier, cache)
    if args.conf is not None:
        detecteur.io["params"]["conf_threshold"] = args.conf
    especes = classifieur.io["params"]["classes"]
    marge = classifieur.io["params"]["crop_margin"]
    taille = detecteur.io["input"]["shape_nchw"][2]
    taille_imagette = classifieur.io["input"]["shape_nchw"][2]
    images = [json.loads(l) for l in (args.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines()]
    images = [e for e in images if e["espece"] in especes]
    if args.max_per_class:
        images = [e for espece in especes for e in [i for i in images if i["espece"] == espece][:args.max_per_class]]
    print(f"{len(images)} images entières de test, détecteur {taille} px, imagette {taille_imagette} px", flush=True)

    _CTX = dict(args=args, detecteur=detecteur, classifieur=classifieur, especes=especes, marge=marge,
                taille=taille, taille_imagette=taille_imagette, images=images)
    lignes, notes, debut = [], [], time.time()
    if args.jobs > 1:
        # Un processus par image : le modèle de référence TOSA n'emploie qu'un cœur (mesuré : OMP sans effet).
        pool = multiprocessing.Pool(args.jobs, initializer=_init_worker, initargs=(vars(args),))
        suite = pool.imap(_traiter, range(len(images)), chunksize=1)
    else:
        suite = map(_traiter, range(len(images)))
    for i, sortie in enumerate(suite):
        if sortie is not None:
            lignes.append(sortie[0])
            notes.append((sortie[1], i))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(images)}, {(time.time() - debut) / (i + 1):.1f} s par image", flush=True)
    if args.jobs > 1:
        pool.close()
    essai = None
    if args.selftest_dir and notes:
        # Image d'essai : celle où le plus d'animaux sont classés, parmi les images réussies ; la première sinon
        meilleure = max(notes, key=lambda n: (n[0], -n[1]))[1]
        essai = _traiter(meilleure, avec_essai=True)[2]

    resultat = {
        "detecteur": args.detector.name, "classifieur": args.classifier.name, "taille": taille,
        "imagette": taille_imagette, "marge": marge, "conf": detecteur.io["params"]["conf_threshold"],
        "ecartees_hors_champ": len(images) - len(lignes), "miroir": args.miroir,
        **chain.bilans(lignes, especes),
        **({"sans_miroir": chain.bilan([{**l, "chaine": l["chaine_sans_miroir"]} for l in lignes])}
           if args.miroir else {}),
        "secondes_par_image": round((time.time() - debut) / max(1, len(images)), 2),
        "lignes": lignes,
    }
    sortie = args.out or args.classifier / "chain.json"
    sortie.write_text(json.dumps(resultat, indent=1, ensure_ascii=False), encoding="utf-8")
    if essai:
        ecrire_essai(args.selftest_dir, *essai[1:], detecteur, classifieur, args.miroir)
        print(f"image d'essai : {essai[1]['image_entiere']}, {len(essai[4])} détection(s)", flush=True)
    print(json.dumps({k: v for k, v in resultat.items() if k != "lignes"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
