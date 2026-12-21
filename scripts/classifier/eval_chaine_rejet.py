"""Chaîne du banc 586 avec rejet du fond (PC, référence TOSA int8, sans relancer le détecteur).

Reprend les boîtes de ``chain.json`` (détecteur 512 déjà exécuté), les recadre comme le banc, les classe avec un export
``--classifier`` (miroir, demi-somme ``(a+b)>>1``) et rejette toute boîte dont ``code(fond) - max(codes espèces) >= m``.
Contrôle : ``--controle`` reclasse avec terrain03 et compare aux logits stockés du banc.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "npu"))
from sdk_eval_chain import ModeleTosa

from mountain import chain
from mountain.crop import crop
from mountain.preprocess import board_view
from mountain.yolov10_decode import iou


def codes_boite(modele, vue, boite, marge):
    k = crop(vue, boite, modele.io["input"]["shape_nchw"][2], marge)
    if k is None:
        return None
    im = k[0]
    a = np.asarray(modele(chain.image_codes(im, modele.io))[0]).reshape(-1)
    b = np.asarray(modele(chain.image_codes(im[:, ::-1], modele.io))[0]).reshape(-1)
    return chain.codes_avec_miroir(a, b).astype(int)


_C = {}


def _init(a, c):
    _C.update(a=a, c=c, f11=ModeleTosa(a.classifier), t03=ModeleTosa(a.terrain03) if a.controle else None,
              frames={e["image_entiere"].replace("/", "\\"): e for e in
                      (json.loads(l) for l in (a.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines())})


def _image(i):
    a, c, f11, t03 = _C["a"], _C["c"], _C["f11"], _C["t03"]
    l = c["lignes"][i]
    e = _C["frames"][l["image"].replace("/", "\\")]
    vue, ref = board_view(a.dataset / e["image_entiere"], c["taille"], e["boite_entiere"])
    boites, ecart = [], 0
    for r in l["resultats"]:
        if r["classe"] != "animal":
            continue
        cf = codes_boite(f11, vue, r["boite"], c["marge"])
        if cf is None:
            continue
        if t03 is not None and i < a.controle and "logits" in r:
            ecart = max(ecart, int(np.abs(codes_boite(t03, vue, r["boite"], c["marge"]) - np.array(r["logits"])).max()))
        boites.append({"boite": r["boite"], "iou": float(iou(r["boite"], ref)), "cf": cf, "ct": np.array(r["logits"])})
    return i, boites, ecart


def frames_e(a, l):
    for x in _E.setdefault("f", [json.loads(t) for t in (a.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines()]):
        if x["image_entiere"].replace("/", "\\") == l["image"].replace("/", "\\"):
            return x


_E = {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chain", type=Path, default=Path("artifacts/banc/exp-512-terrain03-f2dcb8f1/chain.json"))
    ap.add_argument("--dataset", type=Path, default=Path("data/datasets/inat/faune"))
    ap.add_argument("--classifier", type=Path, default=Path("exports/npu/exp-rejet-inconnus-2026-12-16-fond11-he"))
    ap.add_argument("--terrain03", type=Path, default=Path("exports/npu/exp-classifieur-2026-12-16-terrain03-kl40"))
    ap.add_argument("--controle", type=int, default=30, help="images pour lesquelles terrain03 est recalculé et comparé au banc")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--m", type=int, nargs="+", default=[-16])
    ap.add_argument("--out", type=Path, default=Path("artifacts/res/chaine-fond11-rejet.json"))
    a = ap.parse_args()
    c = json.loads(a.chain.read_text(encoding="utf-8"))
    from multiprocessing import Pool
    f11 = ModeleTosa(a.classifier)
    especes = f11.io["params"]["classes"]
    n = len(especes) - 1
    seuil = chain.IOU_RETROUVE
    stats = {"controle_images": a.controle, "ecart_logits_terrain03_max_codes": 0}
    res = {}
    with Pool(a.jobs, initializer=_init, initargs=(a, c)) as pool:
        for k, (i, boites, ecart) in enumerate(pool.imap_unordered(_image, range(len(c["lignes"])), chunksize=4)):
            res[i] = boites
            stats["ecart_logits_terrain03_max_codes"] = max(stats["ecart_logits_terrain03_max_codes"], ecart)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(c['lignes'])}", flush=True)
    lignes = [(l, frames_e(a, l), res[i]) for i, l in enumerate(c["lignes"])]
    sortie = {"banc": str(a.chain), "classifieur": str(a.classifier), "images": len(lignes), **stats, "variantes": {}}
    variantes = {"terrain03_banc": None, "fond11_sans_rejet": None, **{f"fond11_m{m}": m for m in a.m}}
    for nom, m in variantes.items():
        ok = retrouve = juste = animaux_rejetes = fd = fd_rejetees = 0
        for l, e, boites in lignes:
            for b in boites:
                if b["iou"] < seuil:
                    fd += 1
                    fd_rejetees += m is not None and (b["cf"][n] - b["cf"][:n].max()) >= m
            gardes = [b for b in boites if not (m is not None and (b["cf"][n] - b["cf"][:n].max()) >= m)]
            vraies = [b for b in boites if b["iou"] >= seuil]
            if vraies and all(not any(b is g for g in gardes) for b in vraies):
                animaux_rejetes += 1
            meilleur = max(gardes, key=lambda b: b["iou"], default=None)
            if meilleur and meilleur["iou"] >= seuil:
                retrouve += 1
                code = meilleur["ct"] if nom.startswith("terrain03") else meilleur["cf"][:n]
                juste += especes[int(np.argmax(code[:n]))] == e["espece"]
        N = len(lignes)
        sortie["variantes"][nom] = {"chaine": round(juste / N, 4), "animal_retrouve": round(retrouve / N, 4),
                                    "espece_juste_si_retrouve": round(juste / max(retrouve, 1), 4), "images_vrai_animal_rejete": animaux_rejetes,
                                    "boites_sans_animal_annote": fd, "dont_rejetees": int(fd_rejetees)}
    print(json.dumps(sortie, indent=1, ensure_ascii=False))
    a.out.write_text(json.dumps(sortie, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
