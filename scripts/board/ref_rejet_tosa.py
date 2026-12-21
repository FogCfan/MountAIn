"""Ajoute le rejet du fond (marge m) à la sortie de sdk_eval_chain.py (classifieur fond12) : référence du rejeu.

Règle : une boîte est rejetée si c[fond] - max(c[espèces]) >= marge ; son espèce devient « fond ».
Même format que artifacts/res/ref_tosa_fond12_m8_{416,320}_c104.json (clé « rejet », « rejetee » par boîte).
Usage : python scripts/board/ref_rejet_tosa.py <chain.json> <sortie.json> [--marge -8] [--note "…"]"""
import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("chain", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--marge", type=int, default=-8)
    ap.add_argument("--note", default="reference TOSA fond12, annexe qualite, 2026-12-19")
    a = ap.parse_args()
    d = json.loads(a.chain.read_text(encoding="utf-8"))
    n = rej = 0
    for ligne in d["lignes"]:
        for r in ligne.get("resultats", []):
            c = r.get("logits")
            if c is None:   # boîte hors classe animal : pas classée par le HE
                continue
            n += 1
            r["rejetee"] = (c[-1] - max(c[:-1])) >= a.marge
            if r["rejetee"]:
                r["espece"] = "fond"
                rej += 1
    d["rejet"] = {"marge": a.marge, "regle": "c[fond] - max(c[especes]) >= marge", "boites": n, "rejetees": rej,
                  "note": a.note}
    a.out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print(f"{n} boîtes, {rej} rejetées -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
