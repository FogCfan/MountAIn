"""Récolte élargie des négatifs « fond » : dossier neuf, rien d'existant n'est modifié.

Par rapport à ``recolter_fond.py`` (étape 1) :
- (a) images Missouri AVEC animal des séquences hors test : détections « animal » du détecteur flottant 512 (seuil
  0,05) qui ne recouvrent aucune boîte annotée (IoU < 0,1 ET moins de 60 % de la détection dans une boîte annotée,
  pour ne pas prendre la tête d'un animal annoté pour du fond) ;
- (b) seuil 0,05 sur les images vides autorisées ;
- (c) dédoublonnage par séquence : boîtes d'IoU > 0,7 (même séquence) ou empreinte perceptuelle dHash proche
  (distance de Hamming <= 5 sur 64) ; au plus ``--max-par-sequence`` imagettes par séquence ;
- les 300 fonds iNat de l'étape 1 sont recopiés tels quels (déjà filtrés).
Chaque imagette reçoit un ensemble train/val/test (80/10/10), tiré sur la séquence (Missouri) ou l'image (iNat).
Les exclusions de test sont celles de l'étape 1 (49 vides du sous-jeu 150 + leurs séquences, étendues aux images avec
animal des mêmes séquences).
"""
import argparse
import hashlib
import json
import multiprocessing
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recolter_fond as rf  # noqa: E402
from mountain import chain  # noqa: E402
from mountain.preprocess import board_box, board_view  # noqa: E402

CONF = 0.05
CONTENU = 0.6   # une détection dont plus de 60 % est dans une boîte annotée est une partie d'animal, pas du fond
DHASH = 5


def dhash(pix):
    g = np.asarray(Image.fromarray(pix).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def dans(det, ref):
    ix = max(0.0, min(det[2], ref[2]) - max(det[0], ref[0]))
    iy = max(0.0, min(det[3], ref[3]) - max(det[1], ref[1]))
    return ix * iy / max(1e-9, (det[2] - det[0]) * (det[3] - det[1]))


def travail(e):
    refs = [board_box(b, e["largeur"], e["hauteur"], rf.CTX["taille"]) for b in e["boites"]]
    refs = [r for r in refs if r is not None]
    sortie = []
    for img, boite, score, pix in rf.detections(e):
        if any(iou(boite, r) >= 0.1 or dans(boite, r) >= CONTENU for r in refs):
            continue
        sortie.append((img, boite, score, pix, bool(e["boites"])))
    return sortie


def ensemble(cle):
    v = int(hashlib.sha1(cle.encode()).hexdigest(), 16) % 100
    return "test" if v < 10 else "val" if v < 20 else "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/datasets/fond_negatifs_2026-12-16_v2"))
    ap.add_argument("--ancien", type=Path, default=Path("data/datasets/fond_negatifs_2026-12-16"))
    ap.add_argument("--onnx", type=Path, default=rf.SHARED_ROOT / "models/detector/MDV6-yolov10-c_brut_512_plancher8.onnx")
    ap.add_argument("--max-par-sequence", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} existe déjà")
    test = set(json.loads(Path("artifacts/res/sous_jeu_150.json").read_text(encoding="utf-8"))["images"])
    toutes = [json.loads(l) for l in (rf.MISSOURI / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    seq_test = {rf.seq(e["image_entiere"]) for e in toutes if e["image_entiere"] in test}
    gardees = [e for e in toutes if e["image_entiere"] not in test and rf.seq(e["image_entiere"]) not in seq_test]
    print(f"{len(toutes)} images, {len(gardees)} gardées ({sum(1 for e in gardees if not e['boites'])} vides)", flush=True)
    with multiprocessing.Pool(a.jobs, rf.init, (a.onnx, 512, 0.1, CONF, 128)) as p:
        brut = [d for l in p.imap(travail, gardees, chunksize=4) for d in l]
    print(f"{len(brut)} détections hors boîtes annotées avant dédoublonnage", flush=True)
    # Dédoublonnage par séquence, meilleur score d'abord
    brut.sort(key=lambda d: -d[2])
    gardes, par_seq = [], {}
    for img, boite, score, pix, avec in brut:
        s = rf.seq(img)
        h = dhash(pix)
        autres = par_seq.setdefault(s, [])
        if len(autres) >= a.max_par_sequence or any(iou(boite, b) > 0.7 or int((h != hh).sum()) <= DHASH for b, hh in autres):
            continue
        autres.append((boite, h))
        gardes.append((img, boite, score, pix, avec))
    nb_vide = sum(1 for g in gardes if not g[4])
    print(f"{len(gardes)} après dédoublonnage ({nb_vide} sur images vides, {len(gardes) - nb_vide} sur images avec animal)", flush=True)
    man = json.loads((a.ancien / "manifeste.json").read_text(encoding="utf-8"))
    nouveau = {"classe": "fond", "date": "2026-12-16", "version": 2, "detecteur": a.onnx.name, "seuil": CONF,
               "imagette": 128, "licences": man["licences"],
               "regles": "IoU<0,1 et <60 % dans une boîte annotée ; dédoublonnage IoU>0,7 ou dHash<=5, <=12 par séquence ; "
                         "exclusion des séquences du sous-jeu 150 ; ensemble tiré sur la séquence (Missouri) ou l'image (iNat)",
               "imagettes": []}
    (a.out / "missouri_detecteur").mkdir(parents=True)
    (a.out / "inat_fond").mkdir()
    for i, (img, boite, score, pix, avec) in enumerate(gardes):
        nom = f"missouri_detecteur/md_{i:05d}.png"
        Image.fromarray(pix).save(a.out / nom)
        nouveau["imagettes"].append({"fichier": nom, "source": "missouri_detecteur", "image": img, "boite_vue512": boite,
                                     "score": round(score, 4), "image_avec_animal": avec, "licence": "CDLA-Permissive-1.0",
                                     "ensemble": ensemble(rf.seq(img))})
    for x in man["imagettes"]:
        if x["source"] != "inat_fond":
            continue
        shutil.copy(a.ancien / x["fichier"], a.out / x["fichier"])
        nouveau["imagettes"].append({**x, "ensemble": ensemble(x["image"])})
    cnt = {}
    for x in nouveau["imagettes"]:
        k = f"{x['source']}/{x['ensemble']}"
        cnt[k] = cnt.get(k, 0) + 1
    nouveau["effectifs"] = cnt
    (a.out / "manifeste.json").write_text(json.dumps(nouveau, indent=1, ensure_ascii=False), encoding="utf-8")
    print(cnt)


if __name__ == "__main__":
    main()
