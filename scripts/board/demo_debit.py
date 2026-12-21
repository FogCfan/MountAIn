#!/usr/bin/env python3
"""Débit d'écriture de la J-Link vers la SRAM de la carte, SANS arrêter le cœur (loadbin ... noreset) : sert à chiffrer
le nombre d'images par seconde que le mode démo (-DDUAL_DEMO) peut injecter.

    source scripts/board/env.sh
    python scripts/board/carte.py executer --quoi "débit J-Link" -- \
        "$(pwd -W)/.venv/Scripts/python.exe" scripts/board/demo_debit.py --adresse 0x08200000 --tailles 131072 524288 \
        --vitesses 4000 12000 --sortie artifacts/res/demo_debit_sram1.json

Pour chaque vitesse SWD et chaque taille : une session « connect, exit » (référence) et une session qui fait N écritures
(octets aléatoires), puis une relecture (savebin) comparée octet à octet. Le temps d'une écriture = (session - référence) / N.
La zone écrite doit être libre : SRAM1 0x08200000-0x08280000 sur la v6.7 (512 Kio), SRAM8 0x63200000 avec -DDUAL_DEMO.
Refuse la MRAM (0x80000000 et au-delà).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mountain import carte


def session(device: str, commandes: list[str], vitesse: int) -> tuple[float, str]:
    """Durée (s) d'une session J-Link Commander et sa sortie."""
    with tempfile.NamedTemporaryFile("w", suffix=".jlink", delete=False) as f:
        f.write("\n".join(commandes) + "\nexit\n")
    try:
        cmd = [carte.jlink_exe(), "-NoGui", "1", "-device", device, "-if", "SWD", "-speed", str(vitesse),
               "-autoconnect", "1", "-CommandFile", f.name]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        return time.perf_counter() - t0, r.stdout
    finally:
        Path(f.name).unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adresse", type=lambda s: int(s, 0), required=True)
    ap.add_argument("--tailles", type=int, nargs="+", default=[131072, 524288])
    ap.add_argument("--vitesses", type=int, nargs="+", default=[4000], help="kHz")
    ap.add_argument("--n", type=int, default=3, help="écritures par session")
    ap.add_argument("--device", default="AE722F80F55D5_HP")
    ap.add_argument("--sortie", type=Path)
    a = ap.parse_args()
    if max(a.tailles) + a.adresse > 0x80000000 or a.adresse >= 0x80000000:
        sys.exit("adresse en MRAM : refusé")
    rng = bytes(os.urandom(max(a.tailles)))
    resultats = []
    with tempfile.TemporaryDirectory() as tmp:
        for vitesse in a.vitesses:
            ref = statistics.median(session(a.device, ["connect"], vitesse)[0] for _ in range(3))
            for taille in a.tailles:
                f = Path(tmp) / f"d_{taille}.bin"
                f.write_bytes(rng[:taille])
                cmds = ["connect"] + [f"loadbin {f}, 0x{a.adresse:08X} noreset" for _ in range(a.n)]
                cmds += [f"savebin {Path(tmp) / 'relu.bin'}, 0x{a.adresse:08X}, 0x{taille:X}"]
                t, sortie = session(a.device, cmds, vitesse)
                relu = Path(tmp) / "relu.bin"
                ok = relu.exists() and relu.read_bytes() == rng[:taille]
                relu.unlink(missing_ok=True)
                # la relecture (taille octets) fait partie de la session : mesurée à part par une session de lecture seule
                t_lecture, _ = session(a.device, ["connect", f"savebin {Path(tmp) / 'l.bin'}, 0x{a.adresse:08X}, 0x{taille:X}"],
                                       vitesse)
                (Path(tmp) / "l.bin").unlink(missing_ok=True)
                ecriture = (t - t_lecture) / a.n
                r = {"vitesse_khz": vitesse, "octets": taille, "session_s": round(t, 3), "reference_connect_s": round(ref, 3),
                     "lecture_seule_s": round(t_lecture, 3), "ecriture_s": round(ecriture, 3),
                     "debit_ko_s": round(taille / 1024 / ecriture, 1) if ecriture > 0 else None,
                     "relu_identique": ok}
                resultats.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
    if a.sortie:
        a.sortie.parent.mkdir(parents=True, exist_ok=True)
        a.sortie.write_text(json.dumps({"adresse": f"0x{a.adresse:08X}", "n_par_session": a.n, "resultats": resultats},
                                       indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if all(r["relu_identique"] for r in resultats) else 1


if __name__ == "__main__":
    sys.exit(main())
