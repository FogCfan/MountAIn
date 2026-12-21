"""Récolte des négatifs difficiles pour une 11e classe « fond » du classifieur (sans entraînement).

Sources :
- ``missouri_vide`` : détections « animal » du détecteur flottant 512 (seuil abaissé, 0,10) sur les images notées
  vides de Missouri Camera Traps, recadrées par ``mountain.crop.crop`` comme la chaîne (imagette 128, marge du
  classifieur). Sont exclues les 49 images vides du sous-jeu de test ``artifacts/res/sous_jeu_150.json`` ET toute
  image de la même séquence qu'une image de ce sous-jeu (pas de fuite de fond vers le test).
- ``inat_fond`` : recadrages aléatoires sans recouvrement avec la boîte annotée (marge 30 %) et sans animal vu par le détecteur à 0,10, dans les images d'entraînement
  iNat (``sources.csv``, ensemble train). Risque : un second animal non annoté peut s'y trouver.
Sortie : un dossier neuf (refus s'il existe) avec ``<source>/*.png`` et ``manifeste.json``. Rien d'existant n'est modifié.
"""
import argparse
import json
import multiprocessing
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mountain import chain  # noqa: E402
from mountain.crop import crop  # noqa: E402
from mountain.paths import SHARED_ROOT  # noqa: E402
from mountain.preprocess import board_view  # noqa: E402
from mountain.yolov10_decode import decode  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detector"))
import eval_camera_traps as ect  # noqa: E402

MISSOURI = Path("data/datasets/camera_traps/missouri")
INAT = Path("data/datasets/inat/faune")
LICENCE_MISSOURI = ("CDLA-Permissive-1.0 (Community Data License Agreement – Permissive 1.0) : jeu Missouri Camera "
                    "Traps publié par LILA BC ; usage, modification et redistribution permis, y compris commercial, "
                    "avec conservation du texte de la licence ; déjà notée dans frames.jsonl.")
CTX = {}


def seq(chemin):
    return chemin.replace("\\", "/").rsplit("/", 1)[0]


def init(onnx, taille, marge, conf, imagette):
    CTX["sorties"], CTX["reg"], _, _ = ect.detecteur_flottant(onnx)
    CTX.update(taille=taille, marge=marge, conf=conf, imagette=imagette)


def detections(e):
    c = CTX
    vue, _ = board_view(MISSOURI / e["image_entiere"], c["taille"])
    det = decode(c["sorties"](vue), conf=c["conf"], max_det=chain.MAX_DETECTIONS, cls_floor=c["reg"]["plancher"],
                 nms_iou=c["reg"]["nms_iou"], max_candidates=chain.MAX_CANDIDATES)
    sortie = []
    for x1, y1, x2, y2, score, classe in det:
        if c["reg"]["classes"][int(classe)] != chain.ANIMAL:
            continue
        r = crop(vue, (x1, y1, x2, y2), c["imagette"], c["marge"])
        if r is not None:
            sortie.append((e["image_entiere"], [round(float(v), 1) for v in (x1, y1, x2, y2)], float(score), r[0]))
    return sortie


def animal_dans(im):
    """Vrai si le détecteur (seuil de la récolte) trouve un animal dans ce recadrage amené à 512."""
    vue, _ = board_view(im, CTX["taille"])
    det = decode(CTX["sorties"](vue), conf=CTX["conf"], max_det=chain.MAX_DETECTIONS, cls_floor=CTX["reg"]["plancher"],
                 nms_iou=CTX["reg"]["nms_iou"], max_candidates=chain.MAX_CANDIDATES)
    return any(CTX["reg"]["classes"][int(d[5])] == chain.ANIMAL for d in det)


def aleatoires(args, rng):
    """Recadrages de fond sans recouvrement avec la boîte annotée (marge de 10 % de plus de chaque côté)."""
    import csv
    lignes = [r for r in csv.DictReader(open(INAT / "sources.csv", encoding="utf-8")) if r["ensemble"] == "train"]
    rng.shuffle(lignes)
    sortie = []
    for r in lignes:
        if len(sortie) >= args.aleatoires:
            break
        f = INAT / "frames" / r["espece"] / Path(r["fichier"]).name
        if not f.exists():
            continue
        im = Image.open(f).convert("RGB")
        w, h = im.size
        bx = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        m = 0.3 * max(bx[2] - bx[0], bx[3] - bx[1])
        for _ in range(20):
            cote = rng.uniform(0.15, 0.4) * min(w, h)
            x, y = rng.uniform(0, w - cote), rng.uniform(0, h - cote)
            if x + cote < bx[0] - m or x > bx[2] + m or y + cote < bx[1] - m or y > bx[3] + m:
                imagette = crop(np.asarray(im), (x, y, x + cote, y + cote), args.imagette, 0.0)[0]
                if animal_dans(im.crop((int(x), int(y), int(x + cote), int(y + cote)))):
                    continue   # le détecteur y voit un animal (non annoté) : pas un fond
                sortie.append((f.as_posix(), [round(x, 1), round(y, 1), round(x + cote, 1), round(y + cote, 1)], r, imagette))
                break
    return sortie


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/datasets/fond_negatifs_2026-12-16"))
    ap.add_argument("--onnx", type=Path, default=SHARED_ROOT / "models/detector/MDV6-yolov10-c_brut_512_plancher8.onnx")
    ap.add_argument("--taille", type=int, default=512)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imagette", type=int, default=128)
    ap.add_argument("--marge", type=float, default=0.1, help="marge de recadrage du classifieur (model_io crop_margin)")
    ap.add_argument("--aleatoires", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--graine", type=int, default=20261216)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} existe déjà : choisir un autre nom (rien n'est écrasé)")
    test = set(json.loads(Path("artifacts/res/sous_jeu_150.json").read_text(encoding="utf-8"))["images"])
    toutes = [json.loads(l) for l in (MISSOURI / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    seq_test = {seq(e["image_entiere"]) for e in toutes if e["image_entiere"] in test}
    vides = [e for e in toutes if not e["boites"]]
    gardees = [e for e in vides if e["image_entiere"] not in test and seq(e["image_entiere"]) not in seq_test]
    print(f"{len(vides)} vides, {len(gardees)} gardées (hors test et ses séquences)", flush=True)
    with multiprocessing.Pool(args.jobs, init, (args.onnx, args.taille, args.marge, args.conf, args.imagette)) as p:
        trouves = [d for liste in p.imap(detections, gardees, chunksize=4) for d in liste]
    rng = random.Random(args.graine)
    init(args.onnx, args.taille, args.marge, args.conf, args.imagette)
    manifeste = {"classe": "fond", "date": "2026-12-16", "detecteur": args.onnx.name, "seuil": args.conf,
                 "imagette": args.imagette, "images_vides_traitees": len(gardees),
                 "exclusion_test": f"49 vides de sous_jeu_150 + séquences : {len(vides) - len(gardees)} images retirées",
                 "licences": {"missouri_vide": LICENCE_MISSOURI,
                              "inat_fond": "cc-by / cc0 selon la photo (voir attribution par imagette) ; "
                                           "attributions dans data/datasets/inat/faune/sources.csv"},
                 "imagettes": []}
    for i, (img, boite, score, pix) in enumerate(trouves):
        nom = f"missouri_vide/mo_{i:05d}.png"
        (args.out / "missouri_vide").mkdir(parents=True, exist_ok=True)
        Image.fromarray(pix).save(args.out / nom)
        manifeste["imagettes"].append({"fichier": nom, "source": "missouri_vide", "image": img, "boite_vue512": boite,
                                       "score": round(score, 4), "licence": "CDLA-Permissive-1.0"})
    for i, (img, boite, r, pix) in enumerate(aleatoires(args, rng)):
        nom = f"inat_fond/in_{i:05d}.png"
        (args.out / "inat_fond").mkdir(parents=True, exist_ok=True)
        Image.fromarray(pix).save(args.out / nom)
        manifeste["imagettes"].append({"fichier": nom, "source": "inat_fond", "image": img, "boite": boite,
                                       "score": None, "licence": r["licence"], "attribution": r["attribution"]})
    manifeste["par_source"] = {s: sum(1 for x in manifeste["imagettes"] if x["source"] == s)
                               for s in ("missouri_vide", "inat_fond")}
    (args.out / "manifeste.json").write_text(json.dumps(manifeste, indent=1, ensure_ascii=False), encoding="utf-8")
    print(manifeste["par_source"])


if __name__ == "__main__":
    main()
