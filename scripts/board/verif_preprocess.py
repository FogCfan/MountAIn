#!/usr/bin/env python3
"""Vérifie sur la carte la voie Helium du prétraitement (cpp/pipeline_dual/preprocess_helium.cpp), octet par octet.

Deux arrêts par trame (J-Link, HP arrêté) : à l'entrée de ``dualpre::rgb888_to_codes_mve`` (R0 = RGB888, R2 = table,
R3 = tenseur d'entrée du détecteur), puis à l'entrée de ``ModelRunner::invoke`` (prétraitement fini, RGB inchangé).
On relit le RGB, la table et le tenseur, et on recalcule les codes en Python par la formule indépendante
``code = floor(pixel * scale + 0.5)`` (scale = 127/255 en float32, comme ``QuantLut::init``). 0 octet différent attendu.
À lancer sous le verrou : carte.py executer --quoi "…" -- python scripts/board/verif_preprocess.py --axf …
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_chain import registres, session   # noqa: E402
from selftest_chain import symboles           # noqa: E402

N = 512 * 512 * 3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--axf", required=True)
    ap.add_argument("--inj", type=int, default=2, help="trames injectées (aléatoire, rampe)")
    ap.add_argument("--n", type=int, default=3, help="nombre de trames")
    a = ap.parse_args()
    t = symboles(a.axf)
    pre = [adr for nom, (adr, _) in t.items() if "rgb888_to_codes_mve" in nom][0] & ~1
    inv = [adr for nom, (adr, _) in t.items() if nom == "ModelRunner::invoke()" or "ModelRunner6invoke" in nom][0] & ~1
    os.makedirs("build/verif_pre", exist_ok=True)
    d = "build/verif_pre"
    # sonde : adresses des tampons (fixes d'une trame à l'autre)
    sonde, _ = session("AE722F80F55D5_HP", ["connect", "h", f"SetBP 0x{pre:08X} H", "g", "WaitHalt 5000", "regs",
                                            "ClrBP 1", "g"])
    r = [registres(x) for c, x in sonde if c == "regs"][0]
    table, tenseur = r["R2"], r["R3"]
    # double tampon : R0 (RGB du tour) alterne entre rgb_image + 0xB0 et g_dual_rgb_b
    tampons = ([t["rgb_image"][0] + 0xB0, t["g_dual_rgb_b"][0]] if "g_dual_rgb_b" in t and "rgb_image" in t
               else [r["R0"]])
    if r["R0"] not in tampons:
        sys.exit(f"R0 = 0x{r['R0']:08X} n'est aucun des tampons attendus {[hex(x) for x in tampons]}")
    print(f"RGB {[hex(x) for x in tampons]}, table 0x{table:08X}, tenseur 0x{tenseur:08X}")
    # trames injectées (a.inj) : écrites dans le tampon RGB à l'arrêt d'entrée du prétraitement, pour couvrir les 256 valeurs
    rng = np.random.default_rng(1)
    injectees = [rng.integers(0, 256, N, dtype=np.uint8), (np.arange(N) % 256).astype(np.uint8)][: a.inj]
    for k, v in enumerate(injectees):
        v.tofile(f"{d}/inj_{k}.bin")
    # calage de phase : on s'arrête d'abord à l'entrée du prétraitement seule, puis on pose le point d'arrêt d'invoke
    cmd = ["connect", "h", f"SetBP 0x{pre:08X} H", "g", "WaitHalt 5000", f"SetBP 0x{inv:08X} H"]
    for i in range(a.n + len(injectees)):
        cmd += ["regs"]   # arrêt d'entrée : R0 = tampon du tour
        if i >= a.n:
            cmd += [f"loadbin {d}/inj_{i - a.n}.bin, 0x{adr:08X}, noreset" for adr in tampons]
        cmd += ["g", "WaitHalt 5000", "regs"]
        cmd += [f"savebin {d}/rgb_{i}_{k}.bin, 0x{adr:08X}, 0x{N:X}" for k, adr in enumerate(tampons)]
        cmd += [f"savebin {d}/in_{i}.bin, 0x{tenseur:08X}, 0x{N:X}", f"savebin {d}/tab_{i}.bin, 0x{table:08X}, 0x100",
                "g", "WaitHalt 5000"]
    cmd += ["ClrBP 1", "ClrBP 2", "g"]
    blocs, _ = session("AE722F80F55D5_HP", cmd)
    regs = [registres(x) for c, x in blocs if c == "regs"]
    r0 = [x.get("R0") for x in regs[0::2]]   # deux « regs » par trame : le premier donne R0
    if len(r0) != a.n + len(injectees) or any(v not in tampons for v in r0):
        sys.exit(f"arrêts inattendus : R0 = {[hex(v) if v is not None else None for v in r0]}")
    ref_tab = np.floor(np.arange(256, dtype=np.float32) * np.float32(127 / 255) + np.float32(0.5)).astype(np.int8)
    err = 0
    for i in range(a.n + len(injectees)):
        rgb_b = np.fromfile(f"{d}/rgb_{i}_{tampons.index(r0[i])}.bin", np.uint8)
        sortie = np.fromfile(f"{d}/in_{i}.bin", np.int8)
        tab = np.fromfile(f"{d}/tab_{i}.bin", np.int8)
        attendu = ref_tab[rgb_b]
        diff, dtab = int((sortie != attendu).sum()), int((tab != ref_tab).sum())
        print(f"trame {i} : {sortie.size} octets, {diff} différents (table : {dtab} différents ; pixels distincts "
              f"{np.unique(rgb_b).size})")
        err += diff + dtab + (sortie.size != N)
    if len(tampons) == 2 and len(set(r0)) < 2:
        err += 1
        print("ÉCHEC : un seul tampon vérifié")
    print("voie Helium identique à l'octet" if not err else f"ÉCHEC : {err}")
    sys.exit(1 if err else 0)


main()
