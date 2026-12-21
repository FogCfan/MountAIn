#!/usr/bin/env python3
"""Référence PC (modèle de référence TOSA) des images de démonstration : chaîne 512 + fond12, marge −8, miroir.

Chaque image est préparée comme la démo (demo_preparer.preparer, bandes, JPEG qualité 70), décodée par Pillow, puis
passée dans mountain.chain.run (détecteur exp-resolution-2026-12-16-sq512, classifieur fond12-2026-12-16-he, miroir),
avec la règle de rejet de ref_rejet_tosa.py : rejetée si c[fond] - max(c[espèces]) >= marge.

    python scripts/board/demo_ref_pc.py --out artifacts/res/demo_ref_pc_c157.json
"""
import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

RACINE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RACINE / "scripts" / "npu"), str(RACINE / "scripts" / "board")]
from demo_preparer import preparer  # noqa: E402
from sdk_eval_chain import ModeleTosa  # noqa: E402
from mountain import chain  # noqa: E402


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def attendu_credits():
    """{fichier: (attendu, boîte ou None)} lu dans CREDITS.md."""
    res = {}
    for l in (RACINE / "artifacts/demo/CREDITS.md").read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in l.strip("|").split("|")]
        if l.startswith("| ") and c[0].endswith(".jpg"):
            m = re.match(r"([a-zé]+)", c[1])
            box = [float(v.replace(",", ".")) for v in c[5].split()] if re.match(r"[\d,. ]+$", c[5]) else None
            res[c[0]] = (m.group(1) + (" (hors liste)" if "hors liste" in c[1] else ""), box)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=RACINE / "artifacts/demo/images")
    ap.add_argument("--detector", type=Path, default=Path("exports/npu/exp-resolution-2026-12-16-sq512"))
    ap.add_argument("--classifier", type=Path, default=Path("exports/npu/fond12-2026-12-16-he"))
    ap.add_argument("--marge", type=int, default=-8)
    ap.add_argument("--qualite", type=int, default=70)
    ap.add_argument("--n", type=int, help="nombre d'images au plus (essai)")
    ap.add_argument("--tranche", default="0/1", help="i/N : traite les images d'indice ≡ i mod N (parallèle)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cache = RACINE / "artifacts" / "cache_tosa"
    det, cls = ModeleTosa(a.detector, cache), ModeleTosa(a.classifier, cache)
    especes = cls.io["params"]["classes"]
    taille = det.io["input"]["shape_nchw"][2]
    cred = attendu_credits()
    t0 = time.time()
    lignes = []
    for f in sorted(a.images.glob("*.jpg"))[:a.n][int(a.tranche.split('/')[0])::int(a.tranche.split('/')[1])]:
        octets, q = preparer(f, "bandes", a.qualite)
        vue = np.asarray(Image.open(io.BytesIO(octets)).convert("RGB"))
        assert vue.shape == (taille, taille, 3)
        res, _ = chain.run(vue, det, lambda c: cls(c)[0], det.io, cls.io, miroir=True)
        boites = []
        for r in res:
            b = {"boite": [round(float(v), 1) for v in r["boite"]], "score": round(float(r["score"]), 3), "classe": r["classe"]}
            lg = r.get("logits")
            if lg is not None:
                lg = [int(x) for x in lg]
                b["logits"] = lg
                b["rejetee"] = bool(lg[-1] - max(lg[:-1]) >= a.marge)
                b["espece"] = "fond" if b["rejetee"] else r["espece"]
                b["score_espece"] = round(float(r.get("score_espece", 0)), 3)
            boites.append(b)
        att, box = cred[f.name]
        gardees = [b for b in boites if b.get("espece") not in (None, "fond")]
        if att == "vide":
            juste, principal = not gardees, None
        else:
            principal = max(boites, key=lambda b: iou(b["boite"], box)) if box and boites else None
            if principal is not None and iou(principal["boite"], box) < 0.3:
                principal = None
            if att.startswith(("multi", "agouti")) or "hors liste" in att:
                juste = not gardees   # hors liste : rien ne doit être nommé
            else:
                juste = principal is not None and principal.get("espece") == att
        lignes.append({"image": f.name, "attendu": att, "octets": len(octets), "qualite": q, "boites": boites,
                       "principal": principal, "en_trop": len(gardees) - (1 if juste and att != "vide" and principal in gardees else 0),
                       "juste": bool(juste)})
        print(f"{f.name:45s} att={att:22s} {'JUSTE' if juste else 'faux '} " +
              " ".join(f"{b.get('espece', b['classe'])}@{b['score']}" for b in boites), f"{time.time() - t0:.0f}s", flush=True)
    a.out.write_text(json.dumps({"detecteur": a.detector.name, "classifieur": a.classifier.name, "marge": a.marge,
                                 "qualite": a.qualite, "miroir": True, "lignes": lignes}, indent=1, ensure_ascii=False),
                     encoding="utf-8")
    print(sum(l["juste"] for l in lignes), "/", len(lignes))


if __name__ == "__main__":
    main()
