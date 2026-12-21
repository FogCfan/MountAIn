"""Banc de débit du NPU (annexe « Qualité », E0) : N lectures de g_stats du detector_runner par la J-Link -> JSON.

    source scripts/board/env.sh
    python scripts/board/lire_banc_e0.py --axf build/e0_sram0/detector_runner.axf --n 40 --pause-ms 400 \
        --sortie artifacts/res/e0-sram0.json

Lecture à chaud (le cœur n'est pas arrêté), sous le verrou de la carte. Ne garde qu'une valeur par image (champ
`frame`). Donne `npu_ms` (Invoke()), `arena_used` et l'adresse de l'arène lue dans le .axf."""
from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selftest_chain import lire, symboles  # noqa: E402

from mountain import carte  # noqa: E402

STATS = "frame capture_ms preprocess_ms npu_ms decode_us draw_ms loop_ms fps_x10 detections arena_used".split()
ARENE = "_ZN5board12_GLOBAL__N_17g_arenaE"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--axf", type=Path, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--pause-ms", type=int, default=400)
    ap.add_argument("--sortie", type=Path)
    ap.add_argument("--quoi", default="banc E0 : lecture g_stats du detector_runner")
    a = ap.parse_args()
    s = symboles(a.axf)
    with carte.verrou(a.quoi, attente=900):
        lectures = lire("AE722F80F55D5_HP", [("stats", s["g_stats"][0], 0x28)], repetitions=a.n, pause_ms=a.pause_ms)
    lignes, vus = [], set()
    for r in lectures:
        d = dict(zip(STATS, struct.unpack("<10I", r["stats"])))
        if d["frame"] not in vus:
            vus.add(d["frame"])
            lignes.append(d)
    npu = [d["npu_ms"] for d in lignes if d["npu_ms"] > 0]
    sortie = {"axf": str(a.axf), "adresse_arene": f"0x{s[ARENE][0]:08X}" if ARENE in s else None,
              "images_distinctes": len(lignes), "npu_ms": {"moyenne": round(statistics.fmean(npu), 2), "min": min(npu),
              "max": max(npu), "n": len(npu)} if npu else None, "arena_used": lignes[-1]["arena_used"] if lignes else None,
              "lignes": lignes}
    texte = json.dumps(sortie, indent=1)
    if a.sortie:
        a.sortie.write_text(texte, encoding="utf-8")
    print(json.dumps({k: v for k, v in sortie.items() if k != "lignes"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
