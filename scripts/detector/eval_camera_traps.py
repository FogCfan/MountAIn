#!/usr/bin/env python3
# Mesure le détecteur sur des images de pièges photographiques annotées à la main, dont une part sans animal
# (cf. REQ-010, REQ-017, REQ-018, REQ-033) : rappel par boîte et par taille d'animal, et fausses alarmes sur les
# images vides — le cas le plus fréquent sur le terrain, absent des jeux tirés d'iNaturalist.
#
# Les images viennent de scripts/detector/fetch_camera_traps.py (frames.jsonl). Chacune est vue comme sur la
# carte : carré central réduit à l'entrée du détecteur. Une boîte annotée est « retrouvée » si une détection de
# classe animal la recouvre avec un IoU >= 0,5 ; une détection « animal » qui ne recouvre aucune boîte est une
# fausse alarme. Les images dont un animal sort du carré central sont écartées.
#
# Deux modèles, un par lancement, décodés par la même référence (mountain.yolov10_decode) :
#   --detector DOSSIER   l'export int8 du SDK, exécuté par le modèle de référence TOSA (image docker/aidge/) ;
#                        avec --classifier, chaque animal retrouvé est aussi classé (mountain.chain), et l'espèce
#                        est comparée à celle du jeu quand le classifieur la connaît ;
#   --onnx FICHIER       le même détecteur en flottant, par onnxruntime (environnement d'entraînement) ;
#   --pt FICHIER --taille N [--gpu]   idem par torch, sur le GPU : tri en quelques secondes d'une variante.
# La différence entre les deux est ce que coûte la quantification, sur des boîtes tracées à la main.
# --conf accepte plusieurs seuils : chaque image n'est inférée qu'une fois.
#
# --liste FICHIER.json : ne garde que les images de la liste « images » (scripts/detector/tirer_sous_jeu.py).
# --jobs N : N processus en parallèle, un par image (le modèle de référence TOSA n'emploie qu'un cœur) ; même
#            résultat qu'en série, image par image, l'ordre du jeu est conservé.
# --cache-dir DIR : cache exact des sorties du modèle de référence TOSA (clé = empreinte du modèle + codes
#            d'entrée) ; une relance ou un second seuil ne recalcule rien.
#
#   python scripts/detector/eval_camera_traps.py --detector exports/npu/<détecteur> [--classifier exports/npu/<c>] \
#       --dataset data/datasets/camera_traps/missouri --conf 0.25 0.23 --out <fichier.json>
#   python scripts/detector/eval_camera_traps.py --onnx models/detector/<modèle>.onnx --dataset ... --conf 0.25 0.23
import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mountain import chain, config, paths  # noqa: E402
from mountain.preprocess import board_box, board_view  # noqa: E402

#: Taille de référence des côtés ventilés (``par_seuil_ref``) : un animal de 24 à 48 px est vu ainsi dans le carré
#: central réduit à 416 px, quelle que soit l'entrée essayée.
REF_PX = 416
_CACHE_DEFAUT = paths.ARTIFACTS / "cache_tosa"
from mountain.yolov10_decode import decode, iou  # noqa: E402


def cotes_a_la_reference(e):
    """Plus petit côté de chaque boîte annotée, à la taille de référence : celui qu'aurait l'animal dans le carré
    central de l'image réduit à ``REF_PX``. Indépendant de l'entrée du détecteur et de ce que sa vue rogne."""
    return [min(b[2] - b[0], b[3] - b[1]) * REF_PX / min(e["largeur"], e["hauteur"]) for b in e["boites"]]


class ExportTosa:
    """Un export du SDK exécuté par le modèle de référence TOSA : codes int8 NHWC en entrée et en sortie."""

    def __init__(self, dossier, cache=None):
        import tosa_reference_model

        self.execute = tosa_reference_model.run
        self.tosa = (Path(dossier) / "model.tosa").read_bytes()
        self.io = json.loads((Path(dossier) / "model_io.json").read_text(encoding="utf-8"))
        # Cache exact : le modèle de référence TOSA est déterministe, un résultat en cache est identique à un recalcul
        self.cache = Path(cache) if cache else None
        self.empreinte = hashlib.sha1(self.tosa).hexdigest()[:16]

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
        sorties, statut = self.execute(self.tosa, [codes], verbosity="LOW")
        if statut.name != "TOSA_VALID":
            raise RuntimeError(f"modèle de référence TOSA : {statut.name}")
        sorties = [np.asarray(s) for s in sorties]
        if fichier is not None:
            self.cache.mkdir(parents=True, exist_ok=True)
            tmp = fichier.with_name(f"{fichier.stem}.{multiprocessing.current_process().pid}.tmp.npz")
            np.savez(tmp, **{f"s{k}": a for k, a in enumerate(sorties)})
            tmp.replace(fichier)
        return sorties


def detecteur_int8(dossier, cache=None):
    """(fonction vue -> sorties déquantifiées nommées, réglages du décodeur, taille d'entrée, export)."""
    export = ExportTosa(dossier, cache)
    taille = export.io["input"]["shape_nchw"][2]   # hauteur ; la largeur est dans shape_nchw[3]
    p = export.io["params"]

    def sorties(vue):
        return chain.detector_outputs(export(chain.image_codes(vue, export.io)), export.io, taille)

    return sorties, {"classes": p["classes"], "conf": p["conf_threshold"], "nms_iou": p["nms_iou"],
                     "plancher": p["cls_logit_floor"], "largeur": export.io["input"]["shape_nchw"][3]}, taille, export


def detecteur_flottant(onnx_path):
    """Le même détecteur en flottant : entrée NCHW dans [0, 1], six sorties nommées box_p8, cls_p8…"""
    import onnx
    import onnxruntime

    modele = onnx.load(str(onnx_path), load_external_data=False)
    plancher = float({p.key: p.value for p in modele.metadata_props}.get("cls_logit_floor", 0.0))
    # Sur une machine partagée : OMP_NUM_THREADS borne aussi onnxruntime, dont les fils n'attendent pas en boucle
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", "0"))
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = onnxruntime.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    entree = session.get_inputs()[0]
    noms = [s.name for s in session.get_outputs()]

    def sorties(vue):
        x = (vue.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        return {nom: t[0].transpose(1, 2, 0) for nom, t in zip(noms, session.run(None, {entree.name: x}))}

    post = config.detector()["postprocess"]
    return sorties, {"classes": list(config.detector()["model"]["classes"]), "conf": float(post["conf_threshold"]),
                     "nms_iou": float(post["iou_threshold"]), "plancher": plancher,
                     "largeur": entree.shape[3]}, entree.shape[2], None


def detecteur_torch(poids, taille, gpu):
    """Le même détecteur en flottant, par torch (GPU avec --gpu) : tri rapide d'une variante, sans onnxruntime-gpu.

    Poids officiels (.pt) fusionnés, sorties brutes sans plancher (le décodeur ne retranche alors rien) ; le
    résultat doit rejoindre celui de --onnx, à la précision de calcul près (TF32 coupé)."""
    import torch
    from mountain.yolov10 import NOMS_SORTIES, RawOutputs, charger_fusionne

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    appareil = "cuda" if gpu else "cpu"
    modele = RawOutputs(charger_fusionne(poids), 0.0).eval().to(appareil)

    def sorties(vue):
        x = torch.from_numpy((vue.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()).to(appareil)
        with torch.no_grad():
            sortie = modele(x)
        return {nom: t[0].permute(1, 2, 0).float().cpu().numpy() for nom, t in zip(NOMS_SORTIES, sortie)}

    post = config.detector()["postprocess"]
    return sorties, {"classes": list(config.detector()["model"]["classes"]), "conf": float(post["conf_threshold"]),
                     "nms_iou": float(post["iou_threshold"]), "plancher": 0.0, "largeur": taille}, taille, None


def preparer(args):
    """Modèles, seuils et réglages communs à toutes les images. Appelé une fois par processus."""
    sorties, reglages, taille, export = (detecteur_int8(args.detector, args.cache_dir) if args.detector
                                         else detecteur_torch(args.pt, args.taille, args.gpu) if args.pt
                                         else detecteur_flottant(args.onnx))
    seuils = sorted(set(args.conf or [reglages["conf"]]), reverse=True)
    # Les espèces sont données à un seul seuil (le classifieur coûte cher) : celui du modèle, celui du firmware,
    # s'il fait partie des seuils essayés ; sinon le plus haut
    seuil_especes = reglages["conf"] if reglages["conf"] in seuils else seuils[0]
    # Entrée non carrée (16:9) : région de même proportion au lieu du carré central ; hauteur = taille
    largeur = reglages["largeur"] if reglages["largeur"] != taille else None
    classifieur = ExportTosa(args.classifier, args.cache_dir) if args.classifier else None
    # classify_detections ne lit du détecteur que les noms de classes : sans export int8 (--pt, --onnx), un substitut
    det_io = export.io if export else {"params": {"classes": reglages["classes"]}}
    return {"sorties": sorties, "reglages": reglages, "taille": taille, "export": export, "largeur": largeur,
            "seuils": seuils, "seuil_especes": seuil_especes, "classifieur": classifieur, "det_io": det_io,
            "dataset": args.dataset, "camera": args.camera, "miroir": args.miroir,
            "tta": args.tta_miroir}


def fusion_miroir(nommees, nommees_m, largeur_vue, seuil, reglages, mode):
    """Détection en miroir (TTA, annexe « Qualité ») : décode la vue et la vue retournée gauche-droite, remet les
    boîtes du miroir dans le repère de la vue, puis fusionne.

    ``union`` : les deux listes au seuil, puis NMS (REQ-011) ; ``moyenne`` : les deux listes à un seuil bas
    (0,05), score d'une boîte = moyenne de son score et de celui de la meilleure boîte de même classe de l'autre
    vue (IoU > 0,5 ; 0 si aucune), seuil appliqué au score moyen, puis NMS. Rend au plus 5 boîtes (REQ-012)."""
    bas = seuil if mode == "union" else min(seuil, 0.05)
    a, b = (decode(n, conf=bas, max_det=100, cls_floor=reglages["plancher"], nms_iou=reglages["nms_iou"])
            for n in (nommees, nommees_m))
    b = b.copy()
    b[:, [0, 2]] = largeur_vue - b[:, [2, 0]]
    if mode == "union":
        toutes = [d for d in np.concatenate([a, b])]
    else:
        toutes = []
        for x, y in ((a, b), (b, a)):
            for d in x:
                meilleur = max((o[4] for o in y if o[5] == d[5] and iou(o[:4], d[:4]) > 0.5), default=0.0)
                e = d.copy()
                e[4] = (d[4] + meilleur) / 2
                if e[4] > seuil:
                    toutes.append(e)
    toutes.sort(key=lambda r: -r[4])
    gardees = []
    for d in toutes:
        if len(gardees) == chain.MAX_DETECTIONS:
            break
        if all(g[5] != d[5] or iou(g[:4], d[:4]) <= reglages["nms_iou"] for g in gardees):
            gardees.append(d)
    return np.array(gardees).reshape(-1, 6)


#: Contexte du processus courant (rempli par main en série, par _init_worker en parallèle)
CONTEXTE = {}


def _init_worker(args):
    CONTEXTE.update(preparer(args))


def traiter(e):
    """Une image : None si un animal sort du carré central, sinon [(seuil, ligne)] pour chaque seuil."""
    c = CONTEXTE
    taille, largeur, reglages, export, classifieur = c["taille"], c["largeur"], c["reglages"], c["export"], c["classifieur"]
    references = [board_box(b, e["largeur"], e["hauteur"], taille, largeur) for b in e["boites"]]
    if any(r is None for r in references):
        return None
    vue, _ = board_view(c["dataset"] / e["image_entiere"], taille, camera=c["camera"], largeur=largeur)
    cotes_ref = cotes_a_la_reference(e)
    nommees, empreinte = c["sorties"](vue), chain.empreinte_vue(vue)
    nommees_m = c["sorties"](np.ascontiguousarray(vue[:, ::-1])) if c["tta"] else None
    sortie = []
    for seuil in c["seuils"]:
        if c["tta"]:
            detections = fusion_miroir(nommees, nommees_m, vue.shape[1], seuil, reglages, c["tta"])
        else:
            detections = decode(nommees, conf=seuil, max_det=chain.MAX_DETECTIONS, cls_floor=reglages["plancher"],
                                nms_iou=reglages["nms_iou"], max_candidates=chain.MAX_CANDIDATES)
        if classifieur and seuil == c["seuil_especes"]:
            resultats = chain.classify_detections(vue, detections, lambda k: classifieur(k)[0], c["det_io"],
                                                  classifieur.io, miroir=c["miroir"])
        else:
            resultats = [{"boite": d[:4].tolist(), "score": float(d[4]), "classe": reglages["classes"][int(d[5])],
                          "espece": None} for d in detections]
        sortie.append((seuil, {"image": e["image_entiere"], "categorie": e["categorie"], "espece": e["espece"],
                               "empreinte_vue": empreinte, **chain.noter_boites(resultats, references, cotes_ref)}))
    return sortie


def main():
    ap = argparse.ArgumentParser(description="Détecteur sur des images de pièges photographiques annotées à la main")
    modele = ap.add_mutually_exclusive_group(required=True)
    modele.add_argument("--detector", type=Path, help="dossier d'export int8 du détecteur (model.tosa, model_io.json)")
    modele.add_argument("--onnx", type=Path, help="le détecteur en flottant (sorties brutes), par onnxruntime")
    modele.add_argument("--pt", type=Path, help="les poids .pt du détecteur, flottant par torch (avec --taille)")
    ap.add_argument("--taille", type=int, default=416, help="entrée carrée du détecteur avec --pt (défaut 416)")
    ap.add_argument("--gpu", action="store_true", help="avec --pt : sur le GPU (tri rapide)")
    ap.add_argument("--classifier", type=Path, help="dossier d'export int8 du classifieur (détecteur int8 ou flottant)")
    ap.add_argument("--dataset", type=Path, required=True, help="jeu de fetch_camera_traps.py (frames.jsonl)")
    ap.add_argument("--conf", type=float, nargs="+", help="seuils de confiance (défaut : celui du modèle)")
    ap.add_argument("--camera", action="store_true",
                    help="réduit l'image comme le pilote de caméra du SDK (bilinéaire sans filtre, depuis 720 px, "
                         "RGB565) au lieu de la réduction filtrée de Pillow : mountain.preprocess.camera_resize")
    ap.add_argument("--miroir", action="store_true",
                    help="classe aussi l'imagette retournée gauche-droite (firmware -DPIPELINE_FLIP=ON)")
    ap.add_argument("--tta-miroir", choices=["union", "moyenne"],
                    help="détecte aussi sur la vue retournée gauche-droite et fusionne (annexe « Qualité »)")
    ap.add_argument("--liste", type=Path, help="JSON à clé « images » : ne traite que ces images (tirer_sous_jeu.py)")
    ap.add_argument("--max-images", type=int, help="pour un essai : nombre d'images, au plus")
    ap.add_argument("--jobs", type=int, default=1, help="processus en parallèle (un cœur chacun, défaut 1)")
    ap.add_argument("--cache-dir", type=Path, default=_CACHE_DEFAUT,
                    help="cache exact des sorties du modèle de référence TOSA (défaut : artifacts/cache_tosa, partagé)")
    ap.add_argument("--no-cache", action="store_true", help="ne lit ni n'écrit le cache")
    ap.add_argument("--duree", type=float, help="secondes : au-delà, arrêt propre sans --out (relancer, le cache "
                                                "reprend là où on s'est arrêté)")
    ap.add_argument("--out", type=Path, help="fichier JSON du résultat")
    args = ap.parse_args()
    if args.no_cache:
        args.cache_dir = None

    ctx = preparer(args)   # en parallèle, le processus principal n'infère pas : il ne garde que les réglages
    seuils, seuil_especes, export, classifieur = (ctx["seuils"], ctx["seuil_especes"], ctx["export"],
                                                  ctx["classifieur"])
    taille, largeur, reglages = ctx["taille"], ctx["largeur"], ctx["reglages"]
    images = [json.loads(l) for l in (args.dataset / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.liste:
        garder = set(json.loads(args.liste.read_text(encoding="utf-8"))["images"])
        images = [e for e in images if e["image_entiere"] in garder]
    if args.max_images:
        images = images[::max(1, len(images) // args.max_images)][:args.max_images]
    print(f"{len(images)} images, entrée {taille}" + (f" x {largeur}" if largeur else "") + f" px, seuils {seuils}, "
          f"{args.jobs} processus", flush=True)

    lignes, ecartees, debut = {seuil: [] for seuil in seuils}, 0, time.time()
    if args.jobs > 1:
        pool = multiprocessing.Pool(args.jobs, initializer=_init_worker, initargs=(args,))
        suite = pool.imap(traiter, images, chunksize=1)
    else:
        CONTEXTE.update(ctx)
        suite = map(traiter, images)
    traitees = 0
    for sortie in suite:
        if args.duree and time.time() - debut > args.duree:
            break   # relancer la même commande : le cache garde ce qui est fait
        traitees += 1
        if sortie is None:
            ecartees += 1   # un animal sort du carré central
        else:
            for seuil, ligne in sortie:
                lignes[seuil].append(ligne)
        if traitees % 20 == 0:
            print(f"  {traitees}/{len(images)}, {(time.time() - debut) / traitees:.2f} s par image", flush=True)
    if args.jobs > 1:
        if traitees < len(images):
            pool.terminate()
        else:
            pool.close()
        pool.join()
    if traitees < len(images):
        print(f"durée atteinte : {traitees}/{len(images)} images, relancer la même commande", flush=True)
        return

    resultat = {"tta_miroir": args.tta_miroir, "largeur": largeur, "modele": str(args.detector or args.onnx or args.pt), "flottant": export is None, "taille": taille,
                "reduction": "camera" if args.camera else "pillow",
                "jeu": str(args.dataset), "liste": str(args.liste) if args.liste else None,
                "images": len(images) - ecartees, "ecartees_hors_champ": ecartees,
                "secondes": round(time.time() - debut, 1),
                "par_seuil": {str(seuil): chain.bilan_boites(lignes[seuil]) for seuil in seuils},
                "par_seuil_ref416": {str(seuil): chain.bilan_boites(lignes[seuil], "cotes_ref") for seuil in seuils}}
    if classifieur:
        # Espèce donnée aux animaux retrouvés dont le classifieur connaît l'espèce, au seuil seuil_especes
        resultat["classes_du_classifieur"] = list(classifieur.io["params"]["classes"])
        resultat["especes"] = {"classifieur": args.classifier.name, "seuil": seuil_especes, "miroir": args.miroir,
                               **chain.bilan_especes(lignes[seuil_especes], classifieur.io["params"]["classes"])}
    print(json.dumps(resultat, ensure_ascii=False), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**resultat, "lignes": {str(s): l for s, l in lignes.items()}}, indent=1,
                                       ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
