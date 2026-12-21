#!/usr/bin/env python3
"""Compare les détections lues par `demo_injecter.py --chaine` (g_chain) à une référence : boîtes appariées par IoU
(≥ 0,8 pour valoir « même boîte »), espèce par boîte.

    python scripts/board/demo_comparer.py --journal artifacts/res/demo_selftest.json --image selftest_512.rgb \\
        --ref-boites exports/npu/exp-resolution-2026-12-16-selftest512/selftest.json \\
        --ref-carte artifacts/res/lire_c136_porte_he_arrete.json [--sortie artifacts/res/demo_selftest_cmp.json]

- `--ref-boites` : selftest.json (boîtes et espèces de la référence TOSA terrain03) ;
- `--ref-carte` : sortie de `lire_dual.py` sur la v6.7 (boites_derniere_image / especes_derniere_image, espèces en indices) :
  c'est la référence juste pour les espèces, le classifieur étant fond12 et non terrain03.
Rend 0 si chaque boîte de la référence a un homologue à IoU ≥ 0,8 ; les écarts d'espèce sont rapportés, sans faire échouer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CLASSES = ["blaireau", "bouquetin", "cerf", "chamois", "chevreuil", "ecureuil", "lievre", "marmotte", "renard",
           "sanglier", "fond"]
SEUIL = 0.8


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def nom(i: int) -> str:
    return CLASSES[i] if 0 <= i < len(CLASSES) else f"?{i}"


def apparier(ref: list[dict], lus: list[dict]) -> list[dict]:
    """Chaque boîte de la référence reçoit la boîte lue d'IoU maximal (non déjà prise)."""
    pris, res = set(), []
    for r in ref:
        meilleur, mi = 0.0, None
        for j, b in enumerate(lus):
            if j in pris:
                continue
            v = iou(r["boite"], b["boite"])
            if v > meilleur:
                meilleur, mi = v, j
        if mi is not None:
            pris.add(mi)
        res.append({"ref": r, "lue": lus[mi] if mi is not None else None, "iou": round(meilleur, 3),
                    "boite_ok": meilleur >= SEUIL})
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--journal", type=Path, required=True)
    ap.add_argument("--image", required=True, help="début du nom de l'image dans le journal (ex. selftest_512)")
    ap.add_argument("--ref-boites", type=Path, required=True)
    ap.add_argument("--ref-carte", type=Path)
    ap.add_argument("--sortie", type=Path)
    a = ap.parse_args()
    j = json.loads(a.journal.read_text(encoding="utf-8"))
    entrees = [e for e in j["images"] if e["image"].startswith(a.image) and e.get("chain")]
    if not entrees:
        sys.exit(f"aucune entrée « {a.image} » avec g_chain dans {a.journal}")
    e = entrees[-1]
    ch = e["chain"]
    lus = [{"boite": b[:4], "score": b[4], "espece": nom(s), "indice": s, "score_espece": sc}
           for b, s, sc in zip(ch["boites"], ch["especes"], ch["scores"])]
    st = json.loads(a.ref_boites.read_text(encoding="utf-8"))
    ref = [{"boite": d["boite"], "espece": d["espece"], "score": d["score"], "score_espece": d["score_espece"]}
           for d in st["detections"]]
    res = apparier(ref, lus)
    ok_boites = all(r["boite_ok"] for r in res) and len(lus) == len(ref)
    sortie = {"image": e["image"], "detections_lues": ch["detections"], "detections_ref": len(ref),
              "boites_iou_0_8": sum(r["boite_ok"] for r in res), "boites": []}
    if a.ref_carte:
        c = json.loads(a.ref_carte.read_text(encoding="utf-8"))
        rc = [{"boite": b[:4], "indice": s[0], "score_espece": s[1]}
              for b, s in zip(c["boites_derniere_image"], c["especes_derniere_image"])]
        rcm = apparier([{"boite": r["boite"], "espece": nom(r["indice"]), "score_espece": r["score_espece"]} for r in rc], lus)
    else:
        rcm = [None] * len(res)
    meme_espece_carte = 0
    for r, rm in zip(res, rcm):
        lue = r["lue"]
        d = {"boite_ref": [round(x, 1) for x in r["ref"]["boite"]], "iou": r["iou"], "boite_ok": r["boite_ok"],
             "espece_ref_tosa_terrain03": r["ref"]["espece"], "espece_lue": lue["espece"] if lue else None,
             "score_espece_lu": lue["score_espece"] if lue else None}
        if rm and rm["lue"]:
            d["espece_ref_carte_v67"] = rm["ref"]["espece"]
            d["meme_espece_que_carte_v67"] = rm["lue"]["indice"] == [x for x in rc if x["boite"] == rm["ref"]["boite"]][0]["indice"]
            meme_espece_carte += d["meme_espece_que_carte_v67"]
        sortie["boites"].append(d)
    sortie["meme_espece_que_carte_v67"] = meme_espece_carte if a.ref_carte else None
    sortie["boites_toutes_ok"] = ok_boites
    for d in sortie["boites"]:
        print(f"IoU {d['iou']:.3f} {'ok ' if d['boite_ok'] else 'ÉCART'}  ref TOSA : {d['espece_ref_tosa_terrain03']:10s}  "
              f"carte v6.7 : {d.get('espece_ref_carte_v67', '-'):10s}  lue : {d['espece_lue']} ({d['score_espece_lu']})")
    print(f"boîtes IoU ≥ {SEUIL} : {sortie['boites_iou_0_8']}/{len(ref)} ; espèces identiques à la carte v6.7 : "
          f"{sortie['meme_espece_que_carte_v67']}/{len(ref)} ; détections lues {ch['detections']}")
    if a.sortie:
        a.sortie.parent.mkdir(parents=True, exist_ok=True)
        a.sortie.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if ok_boites else 1


if __name__ == "__main__":
    sys.exit(main())
