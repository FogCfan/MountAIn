"""Négatifs « fond » forestiers pour fond12 : v2 + vides WSU Lynx des sites d'entraînement.

Partage PAR EMPLACEMENT DE CAMÉRA (``site`` de WSU Lynx), sans site commun : 60 % des sites en entraînement
(dont 15 % de ceux-ci en validation du classifieur), 40 % tenus à l'écart (listes ``liste_*_ecart.json``, jamais lus
par la récolte). Négatifs : (a) ``wsu_detecteur`` = détections « animal » du détecteur flottant 512 (seuil 0,05) sur
les vides des sites d'entraînement, 3 meilleures par image ; (b) ``wsu_aleatoire`` = un recadrage aléatoire de
fond par vide d'entraînement, écarté si le détecteur y voit un animal. Les cervidés WSU n'entrent pas ici.
Sortie : dossier neuf = copie de ``fond_negatifs_2026-12-16_v2`` + ``wsu_*/`` + ``manifeste.json`` (graine fixe).
"""
import argparse
import hashlib
import json
import multiprocessing
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recolter_fond as rf  # noqa: E402
from mountain import chain  # noqa: E402
from mountain.crop import crop  # noqa: E402
from mountain.preprocess import board_view  # noqa: E402
from mountain.yolov10_decode import decode  # noqa: E402

CONF = 0.05
WSU = Path("data/datasets/wsu_lynx_sous_ensemble_2026-12-16")
GRAINE = 50


def part(site):
    """'train', 'val' ou 'ecart' d'après le seul site (60 % entraînement dont 15 % validation, 40 % écart)."""
    v = int(hashlib.sha1(f"{GRAINE}|{site}".encode()).hexdigest(), 16) % 1000
    return "ecart" if v < 400 else "val" if v < 400 + 90 else "train"


def travail(e):
    c = rf.CTX
    vue, _ = board_view(WSU / e["image_entiere"], c["taille"])
    det = decode(c["sorties"](vue), conf=c["conf"], max_det=chain.MAX_DETECTIONS, cls_floor=c["reg"]["plancher"],
                 nms_iou=c["reg"]["nms_iou"], max_candidates=chain.MAX_CANDIDATES)
    dets = []
    for x1, y1, x2, y2, score, classe in det:
        if c["reg"]["classes"][int(classe)] != chain.ANIMAL:
            continue
        r = crop(vue, (x1, y1, x2, y2), c["imagette"], c["marge"])
        if r is not None:
            dets.append(([round(float(v), 1) for v in (x1, y1, x2, y2)], float(score), r[0]))
    dets.sort(key=lambda d: -d[1])
    # recadrage aléatoire (graine propre à l'image), écarté si le détecteur y voit un animal
    rng = random.Random(f"{GRAINE}|{e['image_entiere']}")
    im = Image.open(WSU / e["image_entiere"]).convert("RGB")
    w, h = im.size
    alea = None
    for _ in range(10):
        cote = rng.uniform(0.15, 0.4) * min(w, h)
        x, y = rng.uniform(0, w - cote), rng.uniform(0, h - cote)
        sous = im.crop((int(x), int(y), int(x + cote), int(y + cote)))
        if not rf.animal_dans(sous):
            alea = ([round(x, 1), round(y, 1), round(x + cote, 1), round(y + cote, 1)],
                    crop(np.asarray(im), (x, y, x + cote, y + cote), c["imagette"], 0.0)[0])
            break
    return e, dets[:3], alea


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/datasets/fond_negatifs_2026-12-16_v3"))
    ap.add_argument("--v2", type=Path, default=Path("data/datasets/fond_negatifs_2026-12-16_v2"))
    ap.add_argument("--onnx", type=Path, default=rf.SHARED_ROOT / "models/detector/MDV6-yolov10-c_brut_512_plancher8.onnx")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} existe déjà")
    frames = [json.loads(l) for l in (WSU / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    for nom in ("vides", "animaux"):
        sel = [l["image_entiere"] for l in frames if (l["categorie"] == "empty") == (nom == "vides") and part(l["site"]) == "ecart"]
        (WSU / f"liste_{nom}_ecart.json").write_text(json.dumps({"images": sel}, indent=1), encoding="utf-8")
    sites = {}
    for l in frames:
        sites.setdefault(part(l["site"]), set()).add(l["site"])
    print({k: len(v) for k, v in sites.items()}, "sites ; communs :", sum(len(sites[x] & sites[y]) for x, y in (("train", "val"), ("train", "ecart"), ("val", "ecart"))))
    cibles = [e for e in frames if e["categorie"] == "empty" and part(e["site"]) != "ecart"]
    shutil.copytree(a.v2, a.out)
    man = json.loads((a.out / "manifeste.json").read_text(encoding="utf-8"))
    man.update(version=3, date="2026-12-16")
    man["licences"]["wsu_lynx"] = "CDLA-Permissive-1.0 (WSU Lynx, LILA BC), https://lila.science/datasets/wsu-lynx/"
    man["regles"] += " ; v3 : + vides WSU Lynx des sites d'entraînement (partage par site, 60/40), détecteur 512 seuil 0,05, 3 meilleures par image, + 1 recadrage aléatoire par vide"
    for d in ("wsu_detecteur", "wsu_aleatoire"):
        (a.out / d).mkdir()
    with multiprocessing.Pool(a.jobs, rf.init, (a.onnx, 512, 0.1, CONF, 128)) as p:
        res = list(p.imap(travail, cibles, chunksize=4))
    for e, dets, alea in res:
        ens = part(e["site"])
        for k, (boite, score, pix) in enumerate(dets):
            nom = f"wsu_detecteur/{len(man['imagettes']):05d}.png"
            Image.fromarray(pix).save(a.out / nom)
            man["imagettes"].append({"fichier": nom, "source": "wsu_detecteur", "image": e["image_entiere"], "site": e["site"], "boite_vue512": boite,
                                     "score": round(score, 4), "licence": "CDLA-Permissive-1.0", "ensemble": ens})
        if alea:
            nom = f"wsu_aleatoire/{len(man['imagettes']):05d}.png"
            Image.fromarray(alea[1]).save(a.out / nom)
            man["imagettes"].append({"fichier": nom, "source": "wsu_aleatoire", "image": e["image_entiere"], "site": e["site"], "boite": alea[0],
                                     "licence": "CDLA-Permissive-1.0", "ensemble": ens})
    cnt = {}
    for x in man["imagettes"]:
        k = f"{x['source']}/{x['ensemble']}"
        cnt[k] = cnt.get(k, 0) + 1
    man["effectifs"] = cnt
    (a.out / "manifeste.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(cnt)


if __name__ == "__main__":
    main()
