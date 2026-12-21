#!/usr/bin/env python3
"""Synthèse des diagnostics c122 : animaux retrouvés flottant / int8, grands plans, rapport int8/flottant par tête."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2] / "artifacts/res"
def trouve(m): return bool(m) and m["classe"] == 0 and m["iou"] >= 0.5
out = {}
for t, refn in ((640, "ref_tosa_fond12_m8_640_c109.json"), (512, "rejeu_fond12_c61.json"), (416, "ref_tosa_fond12_m8_416_c104.json")):
    f = R / f"c122_diag{t}.json"
    if not f.exists(): continue
    d = json.loads(f.read_text(encoding="utf-8"))
    r = {}
    for nom, crit in (("tous", lambda e: True), ("cote_px>=300", lambda e: e["cote_px"] >= 300),
                      ("cote>=0.47*vue", lambda e: max(e["boite_ref"][2] - e["boite_ref"][0], e["boite_ref"][3] - e["boite_ref"][1]) >= 0.47 * t)):
        s = [e for e in d if crit(e)]
        r[nom] = {"n": len(s), "flottant": sum(trouve(e["flottant"]["meilleure_0.25"]) for e in s), "int8": sum(trouve(e["int8"]["meilleure_0.25"]) for e in s)}
    for p in ("p8", "p16", "p32"):
        rat = [e["ancres"][p]["animal_logit_int8_max"] / e["ancres"][p]["animal_logit_flottant_max"] for e in d
               if p in e["ancres"] and e["ancres"][p]["animal_logit_flottant_max"] >= 4]
        fl = [e["ancres"][p]["animal_logit_flottant_max"] for e in d if p in e["ancres"] and e["ancres"][p]["animal_logit_flottant_max"] >= 4]
        r[p] = {"n": len(rat), "ratio_median": round(float(np.median(rat)), 3) if rat else None, "ratio_min": round(float(min(rat)), 3) if rat else None}
    out[t] = r
    print(t, json.dumps(r, ensure_ascii=False))
(R / "c122_synthese.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
