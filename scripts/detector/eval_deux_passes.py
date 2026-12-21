#!/usr/bin/env python3
# Détection en deux passes sur les pièges photo, référence TOSA int8, PC seulement.
#
# Passe 1 : carré central réduit à 512 (comme la carte). Passe 2, seulement si une détection est « douteuse » (score
# entre ``bas`` et le seuil 0,25) ou petite (côté < ``petit`` px dans l'image d'origine) : fenêtre native de 512 px
# centrée sur la boîte (768 → 512 si la boîte est trop près d'un bord ou trop grande), même export, boîtes ramenées
# dans le repère de la vue de la passe 1, fusion (seuil 0,25, NMS 0,45, 5 détections au plus).
# Notation identique à eval_camera_traps.py (mêmes références, même ventilation ``par_seuil_ref416``).
#
#   python scripts/detector/eval_deux_passes.py --detector exports/npu/<export 512> --dataset <jeu> \
#       --liste artifacts/res/sous_jeu_150.json --cache-dir artifacts/cache_tosa --jobs 3 --duree 480 \
#       --out artifacts/res/ct150-2passes
#   (sortie : <out>-<variante>.json ; relancer la même commande après un arrêt par --duree)
import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_camera_traps as ect  # noqa: E402
from mountain import chain  # noqa: E402
from mountain.preprocess import board_box, board_geometry, board_view  # noqa: E402
from mountain.yolov10_decode import decode  # noqa: E402

SEUIL = 0.25
#: variante -> (seuil bas des détections douteuses, côté « petit » en px de l'image d'origine)
VARIANTES = {"A": (0.15, 48.0), "B": (0.15, 0.0), "C": (0.10, 48.0)}
BAS_MIN = min(b for b, _ in VARIANTES.values())
CTX = {}


def _init(args):
    sorties, reglages, taille, export = ect.detecteur_int8(args.detector, args.cache_dir)
    CTX.update(sorties=sorties, reglages=reglages, taille=taille, args=args)


def detections(vue, conf):
    r = CTX["reglages"]
    return decode(CTX["sorties"](vue), conf=conf, max_det=chain.MAX_DETECTIONS * 4, cls_floor=r["plancher"],
                  nms_iou=r["nms_iou"], max_candidates=chain.MAX_CANDIDATES)


def fenetre(cx, cy, cote_boite, W, H):
    """Fenêtre native carrée (x0, y0, côté) centrée sur (cx, cy) : 512 px, 768 si la boîte est au bord ou grande."""
    for w in (512, 768):
        w = min(w, W, H)
        x0, y0 = cx - w / 2, cy - w / 2
        decale = x0 < 0 or y0 < 0 or x0 + w > W or y0 + w > H
        if not decale and cote_boite <= 0.6 * w:
            break
    x0, y0 = min(max(x0, 0), W - w), min(max(y0, 0), H - w)
    return int(round(x0)), int(round(y0)), int(w)


def fusion(listes, view_box_clip):
    """NMS (IoU 0,45) sur les boîtes de plusieurs passes, 5 au plus ; ``listes`` : dicts boite/score/classe."""
    tout = sorted((d for l in listes for d in l), key=lambda d: -d["score"])
    gardees = []
    for d in tout:
        if all(d["classe"] != g["classe"] or chain.iou(d["boite"], g["boite"]) <= CTX["reglages"]["nms_iou"] for g in gardees):
            gardees.append(d)
    return gardees[:chain.MAX_DETECTIONS]


def en_dicts(dets, classes, transf=None, vw=None):
    sortie = []
    for d in dets:
        b = [float(x) for x in d[:4]]
        if transf:
            b = transf(b)
        if vw:
            b = [min(max(b[0], 0), vw), min(max(b[1], 0), vw), min(max(b[2], 0), vw), min(max(b[3], 0), vw)]
        sortie.append({"boite": b, "score": float(d[4]), "classe": classes[int(d[5])]})
    return sortie


def traiter(e):
    a, taille, classes = CTX["args"], CTX["taille"], CTX["reglages"]["classes"]
    refs = [board_box(b, e["largeur"], e["hauteur"], taille) for b in e["boites"]]
    if any(r is None for r in refs):
        return None
    chemin = a.dataset / e["image_entiere"]
    vue, _ = board_view(chemin, taille)
    cotes_ref = ect.cotes_a_la_reference(e)
    W, H = e["largeur"], e["hauteur"]
    gauche, haut, cote, _, ech = board_geometry(W, H, taille)
    brutes = detections(vue, BAS_MIN)
    p1 = [d for d in brutes if d[4] >= SEUIL]
    p1_dicts = en_dicts(p1, classes)
    img = None
    sortie = {}
    for nom, (bas, petit) in VARIANTES.items():
        decl = [d for d in brutes if (bas <= d[4] < SEUIL) or (d[4] >= SEUIL and petit
                and min(d[2] - d[0], d[3] - d[1]) / ech < petit)]
        passe2 = bool(decl)
        res = p1_dicts
        if passe2:
            d0 = max(decl, key=lambda d: d[4])
            bx = [d0[0] / ech + gauche, d0[1] / ech + haut, d0[2] / ech + gauche, d0[3] / ech + haut]
            x0, y0, w = fenetre((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, max(bx[2] - bx[0], bx[3] - bx[1]), W, H)
            if img is None:
                img = Image.open(chemin).convert("RGB")
            vue2 = np.asarray(img.crop((x0, y0, x0 + w, y0 + w)).resize((taille, taille), Image.BILINEAR))
            d2 = decode(CTX["sorties"](vue2), conf=SEUIL, max_det=chain.MAX_DETECTIONS, cls_floor=CTX["reglages"]["plancher"],
                        nms_iou=CTX["reglages"]["nms_iou"], max_candidates=chain.MAX_CANDIDATES)
            f = w / taille
            res = fusion([p1_dicts, en_dicts(d2, classes, lambda b: [(b[0] * f + x0 - gauche) * ech, (b[1] * f + y0 - haut) * ech,
                                                                      (b[2] * f + x0 - gauche) * ech, (b[3] * f + y0 - haut) * ech],
                                             vw=taille)], None)
        else:
            res = fusion([p1_dicts], None)
        for r in res:
            r["espece"] = None
        sortie[nom] = {"passe2": passe2, "ligne": {"image": e["image_entiere"], "categorie": e["categorie"], "espece": e["espece"],
                                                    **chain.noter_boites(res, refs, cotes_ref)}}
    return sortie


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--liste", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--duree", type=float)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    images = [json.loads(l) for l in (args.dataset / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    garder = set(json.loads(args.liste.read_text(encoding="utf-8"))["images"])
    images = [e for e in images if e["image_entiere"] in garder]
    print(f"{len(images)} images, variantes {VARIANTES}, {args.jobs} processus", flush=True)
    debut, resultats, n = time.time(), [], 0
    pool = multiprocessing.Pool(args.jobs, initializer=_init, initargs=(args,))
    for s in pool.imap(traiter, images, chunksize=1):
        if args.duree and time.time() - debut > args.duree:
            break
        n += 1
        resultats.append(s)
        if n % 10 == 0:
            print(f"  {n}/{len(images)}, {(time.time() - debut) / n:.1f} s par image", flush=True)
    if n < len(images):
        pool.terminate()
        pool.join()
        print(f"durée atteinte : {n}/{len(images)}, relancer la même commande", flush=True)
        return
    pool.close()
    pool.join()
    for nom, (bas, petit) in VARIANTES.items():
        vals = [r[nom] for r in resultats if r is not None]
        lignes = [v["ligne"] for v in vals]
        bilan = {"variante": nom, "seuil_bas": bas, "petit_px": petit, "images": len(lignes),
                 "part_passe2": round(sum(v["passe2"] for v in vals) / len(vals), 4),
                 "cout_npu_ms": round(104 * (1 + sum(v["passe2"] for v in vals) / len(vals)), 1),
                 "par_seuil_ref416": {str(SEUIL): chain.bilan_boites(lignes, "cotes_ref")}}
        print(json.dumps(bilan, ensure_ascii=False), flush=True)
        f = args.out.parent / f"{args.out.name}-{nom}.json"
        f.write_text(json.dumps({**bilan, "lignes": {str(SEUIL): lignes},
                                 "passe2_images": [l["image"] for l, v in zip(lignes, vals) if v["passe2"]]},
                                indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
