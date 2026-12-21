#!/usr/bin/env python3
"""Vérifie sur la carte le redimensionnement caméra Helium (cpp/pipeline_dual/camera_resize.cpp).

La J-Link arrête le HP à l'entrée de ``dual_run_chain`` (redimensionnement fait), relit la trame
brute RGB565 (``raw_image``, intacte puisque le nouveau code ne la recadre plus en place) et le tampon RGB888
(``rgb_image``), puis le binaire hôte compare ce tampon à l'ancien algorithme du SDK appliqué à la même trame.
Dans les deux cas, 0 octet différent attendu. À lancer sous le verrou : carte.py executer --quoi "…" -- python …

    python scripts/board/verif_redim.py --axf build/pipeline_dual_hp/pipeline_dual_hp.axf --hote /tmp/host_resize.exe
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_chain import registres, session   # noqa: E402
from selftest_chain import symboles       # noqa: E402

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--axf", required=True)
    ap.add_argument("--hote", required=True, help="binaire hôte host_resize (cpp/pipeline_dual/host_test_resize)")
    ap.add_argument("--n", type=int, default=3, help="nombre de trames")
    ap.add_argument("--largeur", type=int, default=512)
    a = ap.parse_args()
    t = symboles(a.axf)
    arret = [adr for nom, (adr, _) in t.items() if "dual_run_chain" in nom][0] & ~1
    raw = t["raw_image"]
    # +0xB0 : en-tête TIFF de rgb_image ; double tampon : le second tampon g_dual_rgb_b, s'il existe
    tampons = [t["rgb_image"][0] + 0xB0] + ([t["g_dual_rgb_b"][0]] if "g_dual_rgb_b" in t else [])
    octets_rgb = a.largeur * a.largeur * 3
    erreurs = 0
    import os
    os.makedirs("build/verif_redim", exist_ok=True)
    if True:
        tmp = "build/verif_redim"
        # deux arrêts par trame : à l'entrée de get_image_data (la trame brute vient d'arriver, la caméra est au repos),
        # puis à l'entrée de dual_run_chain (le redimensionnement est fait) : la trame brute et son résultat concordent
        entree = [adr for nom, (adr, _) in t.items() if nom == "__wrap_get_image_data"][0] & ~1
        # calage de phase : d'abord seulement le point d'arrêt de get_image_data, puis celui de dual_run_chain
        # (en double tampon, le premier arrêt pourrait sinon tomber sur dual_run_chain : ordre des arrêts décalé)
        cmd = ["connect", "h", f"SetBP 0x{entree:08X} H", "g", "WaitHalt 5000", f"SetBP 0x{arret:08X} H"]
        for i in range(a.n):
            cmd += [f"savebin {tmp}/raw_{i}.bin, 0x{raw[0]:08X}, 0x{1280 * 720 * 2:X}",
                    "g", "WaitHalt 5000", "regs"]
            cmd += [f"savebin {tmp}/rgb_{i}_{k}.bin, 0x{adr:08X}, 0x{octets_rgb:X}" for k, adr in enumerate(tampons)]
            cmd += ["g", "WaitHalt 5000"]
        cmd += ["ClrBP 1", "ClrBP 2", "g"]
        blocs, _ = session("AE722F80F55D5_HP", cmd)
        r0 = [registres(x).get("R0") for c, x in blocs if c == "regs"]
        if len(r0) != a.n or any(v not in tampons for v in r0):
            sys.exit(f"arrêts inattendus : R0 = {[hex(v) if v is not None else None for v in r0]}")
        for i in range(a.n):
            k = tampons.index(r0[i])
            r = subprocess.run([a.hote, f"{tmp}/raw_{i}.bin", f"{tmp}/rgb_{i}_{k}.bin", str(a.largeur),
                                str(a.largeur)], capture_output=True, text=True)
            print(f"trame {i} (tampon {k}) : {r.stdout.strip()}")
            erreurs += r.returncode
        if len(tampons) == 2 and len(set(r0)) < 2:
            sys.exit("un seul tampon vérifié")
    sys.exit(1 if erreurs else 0)

main()
