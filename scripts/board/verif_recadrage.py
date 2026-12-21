"""Imagettes du bi-cœur lues par la J-Link dans la zone partagée (recadrage rapide) : à lancer sur le
firmware selftest (image d'essai constante, donc imagettes constantes), une fois par version, puis ``--comparer``.

    python scripts/board/verif_recadrage.py --axf <.axf> --sortie artifacts/res/imagettes_v64.npz
    python scripts/board/verif_recadrage.py --comparer artifacts/res/imagettes_v64.npz artifacts/res/imagettes_v65.npz

Disposition (dual_mailbox.hpp, dual_shared.hpp) : g_dual + 0x60 = boîte ; trois compteurs de 32 o ; deux
emplacements de 245 984 o : Request 64 o, Response 160 o, puis 5 imagettes espacées de 49 152 o.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selftest_chain import lire, symboles  # noqa: E402

BOITE, EMPL, REQ, RSP, PAS = 0x60 + 0x60, 245984, 64, 160, 128 * 128 * 3


def extraire(axf):
    from mountain import carte
    s = symboles(axf)
    taille = BOITE + 2 * EMPL
    with carte.verrou("lecture des imagettes (verif_recadrage.py)", attente=900):
        r = lire("AE722F80F55D5_HP", [("dual", s["g_dual"][0], taille)], repetitions=1)[0]["dual"]
    out = {}
    for e in range(2):
        base = BOITE + e * EMPL
        frame, nb, cote = struct.unpack_from("<3I", r, base)
        out[f"meta{e}"] = np.array([frame, nb, cote], dtype=np.uint32)
        for k in range(nb):
            o = base + REQ + RSP + k * PAS
            out[f"e{e}_k{k}"] = np.frombuffer(r, dtype=np.uint8, count=cote * cote * 3, offset=o).copy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axf")
    ap.add_argument("--sortie")
    ap.add_argument("--comparer", nargs=2)
    a = ap.parse_args()
    if a.comparer:
        x, y = (np.load(p) for p in a.comparer)
        cles = sorted(k for k in x.files if k.startswith("e"))
        total = diff = manque = 0
        for c in cles:
            if c not in y.files or x[c].shape != y[c].shape:
                manque += 1
                continue
            total += x[c].size
            diff += int((x[c] != y[c]).sum())
        print(f"{len(cles)} imagettes comparées, {total} octets, {diff} différents, {manque} absentes/de taille différente")
        return 1 if diff or manque or not cles else 0
    out = extraire(a.axf)
    np.savez(a.sortie, **out)
    print("imagettes :", {k: v.size for k, v in out.items() if k.startswith("e")}, "meta", out["meta0"], out["meta1"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
