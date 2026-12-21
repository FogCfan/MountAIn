"""Chronomètre les étapes d'un rejeu J-Link : connexion, écriture d'une image, tour du firmware, lecture de g_chain.

Chaque étape se mesure par différence entre une session J-Link qui la répète N fois et la session de base.
Le point d'arrêt est retiré et le cœur relancé à la fin ; rien n'est flashé. Sous le verrou de la carte.
Usage : python scripts/board/chrono_rejeu.py --axf <pipeline_dual_hp.axf> --octets 786432 --speed 4000 12000
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from replay_chain import registres, MRAM
from selftest_chain import symboles
from mountain import carte


def duree(device, speed, commandes):
    with tempfile.NamedTemporaryFile("w", suffix=".jlink", delete=False) as f:
        f.write("\n".join(commandes) + "\nexit\n")
    t = time.perf_counter()
    try:
        sortie = carte.jlink(device, Path(f.name), quoi="chronométrage du rejeu (chrono_rejeu.py)", speed=speed).stdout
    finally:
        Path(f.name).unlink()
    return time.perf_counter() - t, sortie


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axf", type=Path, required=True)
    ap.add_argument("--octets", type=int, default=512 * 512 * 3)
    ap.add_argument("--speed", type=int, nargs="+", default=[4000])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--device", default="AE722F80F55D5_HP")
    a = ap.parse_args()
    table = symboles(a.axf)
    arret = [x for nom, (x, _) in table.items() if "run_chain" in nom][0] & ~1
    g, taille_g = table["g_chain"]
    base = ["connect", "h", f"SetBP 0x{arret:08X} H", "g", "WaitHalt 5000", "regs"]
    fin = ["ClrBP 1", "g"]
    _, brut = duree(a.device, a.speed[0], base + fin)
    tampon = registres(brut)["R0"]
    if tampon >= MRAM:
        sys.exit("tampon hors SRAM")
    with tempfile.TemporaryDirectory() as tmp:
        vue = Path(tmp) / "vue.bin"
        vue.write_bytes(np.random.default_rng(0).integers(0, 255, a.octets, dtype=np.uint8).tobytes()) if False else None
        # contenu neutre : on relit d'abord le tampon pour le réécrire à l'identique
        _, _ = duree(a.device, a.speed[0], base + [f"savebin {vue}, 0x{tampon:08X}, 0x{a.octets:X}"] + fin)
        n = a.n
        for v in a.speed:
            t0, _ = duree(a.device, v, base + fin)
            t_w, _ = duree(a.device, v, base + [f"loadbin {vue}, 0x{tampon:08X} noreset"] * n + fin)
            t_r, _ = duree(a.device, v, base + [f"savebin {Path(tmp)/'r.bin'}, 0x{tampon:08X}, 0x{a.octets:X}"] * n + fin)
            t_g, _ = duree(a.device, v, base + ["g", "WaitHalt 5000", "regs"] * n + fin)
            t_c, _ = duree(a.device, v, base + [f"savebin {Path(tmp)/'c.bin'}, 0x{g:08X}, 0x{taille_g:X}"] * n + fin)
            print(f"vitesse {v} kHz : session de base {t0:.2f} s ; par image : écriture {(t_w-t0)/n:.2f} s, "
                  f"relecture image {(t_r-t0)/n:.2f} s, tour firmware {(t_g-t0)/n:.2f} s, "
                  f"lecture g_chain {(t_c-t0)/n:.2f} s", flush=True)


if __name__ == "__main__":
    with carte.verrou("chronométrage du rejeu (chrono_rejeu.py)"):
        main()
