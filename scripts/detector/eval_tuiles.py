#!/usr/bin/env python3
# Détection en tuiles sur les pièges photo, référence TOSA int8, PC seulement.
# Chaque tuile (fenêtre carrée de l'image source) est réduite à 512 × 512 et passée dans le même export ; les boîtes
# sont ramenées dans le repère de la vue de la passe 1 (carré central réduit à 512) pour être notées comme
# eval_camera_traps.py (mêmes références, ``par_seuil_ref416``). Fusion : seuil 0,25, NMS 0,45, 5 au plus.
# Variantes (nombre de passes NPU entre parenthèses) :
#   T2  (2) deux tuiles carrées de la hauteur de l'image, côte à côte (x = 0 et W - H) : couvre toute la largeur ;
#   G4  (4) grille 2 × 2 du carré central, recouvrement 12 % : zoom ≈ 1,8 ;
#   G4P (5) G4 + la vue entière (passe 1) ;
#   T3  (3) trois tuiles carrées de la hauteur de l'image (1 × 3), si --t3.
#   python scripts/detector/eval_tuiles.py --detector exports/npu/<export 512> --dataset <jeu> --liste <liste> \
#       --cache-dir artifacts/cache_tosa --jobs 3 --duree 480 --out artifacts/res/ct150-tuiles
import argparse, json, multiprocessing, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_camera_traps as ect  # noqa: E402
from mountain import chain  # noqa: E402
from mountain.preprocess import board_box, board_geometry, board_view  # noqa: E402
from mountain.yolov10_decode import decode  # noqa: E402

SEUIL, OV = 0.25, 0.12
CTX = {}


def _init(args):
    sorties, reglages, taille, _ = ect.detecteur_int8(args.detector, args.cache_dir)
    CTX.update(sorties=sorties, r=reglages, taille=taille, args=args)


def tuiles(nom, W, H, g, c):
    """Fenêtres (x0, y0, côté) dans l'image source."""
    if nom in ("T2", "T3"):
        n = 2 if nom == "T2" else 3
        return [(round(i * (W - H) / (n - 1)), 0, H) for i in range(n)]
    cote = round(c * (1 + OV) / 2)   # côté du carré central c : deux tuiles recouvrant de OV
    gx, gy = g
    return [(gx + round(i * (c - cote)), gy + round(j * (c - cote)), cote) for j in range(2) for i in range(2)]


def dets(vue):
    r = CTX["r"]
    d = decode(CTX["sorties"](vue), conf=SEUIL, max_det=20, cls_floor=r["plancher"], nms_iou=r["nms_iou"],
               max_candidates=chain.MAX_CANDIDATES)
    return d


def traiter(e):
    a, t, r = CTX["args"], CTX["taille"], CTX["r"]
    refs = [board_box(b, e["largeur"], e["hauteur"], t) for b in e["boites"]]
    if any(x is None for x in refs):
        return None
    W, H = e["largeur"], e["hauteur"]
    chemin = a.dataset / e["image_entiere"]
    vue, _ = board_view(chemin, t)
    gauche, haut, c, _, ech = board_geometry(W, H, t)
    img = Image.open(chemin).convert("RGB")
    classes = r["classes"]

    def en_vue(d, x0, y0, w):
        f, out = w / t, []
        for x in d:
            b = [(x[0] * f + x0 - gauche) * ech, (x[1] * f + y0 - haut) * ech, (x[2] * f + x0 - gauche) * ech, (x[3] * f + y0 - haut) * ech]
            s = (b[2] - b[0]) * (b[3] - b[1])
            b = [min(max(v, 0), t) for v in b]
            if s > 0 and (b[2] - b[0]) * (b[3] - b[1]) >= 0.5 * s:
                out.append({"boite": b, "score": float(x[4]), "classe": classes[int(x[5])], "espece": None})
        return out

    p1 = en_vue(dets(vue), gauche, haut, c)   # la vue entière = la fenêtre du carré central
    memo, res = {}, {}
    for nom in ("T2", "T3", "G4"):
        if (nom == "T3" and not a.t3) or (nom == "T2" and not a.t2):
            continue
        L = []
        for (x0, y0, w) in tuiles(nom, W, H, (gauche, haut), c):
            L.append(en_vue(dets(np.asarray(img.crop((x0, y0, x0 + w, y0 + w)).resize((t, t), Image.BILINEAR))), x0, y0, w))
        memo[nom] = L
    for nom, listes in ([("T2", memo["T2"])] if a.t2 else []) + [("G4", memo["G4"]), ("G4P", memo["G4"] + [p1])] + ([("T3", memo["T3"])] if a.t3 else []):
        tout = sorted((d for l in listes for d in l), key=lambda d: -d["score"])
        g = []
        for d in tout:
            if all(d["classe"] != k["classe"] or chain.iou(d["boite"], k["boite"]) <= r["nms_iou"] for k in g):
                g.append(d)
        g = g[:chain.MAX_DETECTIONS]
        res[nom] = {"passes": len(listes) - (1 if nom == "G4P" else 0) + (1 if nom == "G4P" else 0),
                    "ligne": {"image": e["image_entiere"], "categorie": e["categorie"], "espece": e["espece"],
                              **chain.noter_boites(g, refs, ect.cotes_a_la_reference(e))}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", type=Path, required=True); ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--liste", type=Path, required=True); ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--duree", type=float)
    ap.add_argument("--t3", action="store_true"); ap.add_argument("--t2", action="store_true"); ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    imgs = [json.loads(l) for l in (args.dataset / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    garder = set(json.loads(args.liste.read_text(encoding="utf-8"))["images"])
    imgs = [e for e in imgs if e["image_entiere"] in garder]
    print(f"{len(imgs)} images, {args.jobs} processus", flush=True)
    debut, out, n = time.time(), [], 0
    pool = multiprocessing.Pool(args.jobs, initializer=_init, initargs=(args,))
    for s in pool.imap(traiter, imgs, chunksize=1):
        if args.duree and time.time() - debut > args.duree:
            break
        n += 1; out.append(s)
        if n % 10 == 0:
            print(f"  {n}/{len(imgs)}", flush=True)
    if n < len(imgs):
        pool.terminate(); pool.join(); print(f"durée atteinte : {n}/{len(imgs)}, relancer", flush=True); return
    pool.close(); pool.join()
    passes = {"T2": 2, "T3": 3, "G4": 4, "G4P": 5}
    for nom in out[0] if out and out[0] else []:
        pass
    noms = (["T2"] if args.t2 else []) + ["G4", "G4P"] + (["T3"] if args.t3 else [])
    for nom in noms:
        lignes = [s[nom]["ligne"] for s in out if s]
        b = {"variante": nom, "passes": passes[nom], "cout_npu_ms": 104 * passes[nom], "images": len(lignes),
             "par_seuil_ref416": {str(SEUIL): chain.bilan_boites(lignes, "cotes_ref")}}
        print(json.dumps(b, ensure_ascii=False), flush=True)
        (args.out.parent / f"{args.out.name}-{nom}.json").write_text(json.dumps({**b, "lignes": {str(SEUIL): lignes}}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
