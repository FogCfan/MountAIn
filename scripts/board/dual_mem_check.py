#!/usr/bin/env python3
"""Contrôle des deux images du bi-cœur HP + HE (REQ-024 à REQ-026) : aucun recouvrement mémoire.

Règles, sur les sections ALLOC de chaque ELF (``readelf -S``) :
- les plages d'exécution (VMA) des deux images sont disjointes, sauf ``.bss.dual_shared`` : même adresse, même taille ;
- les TCM (ITCM 0x01000000, DTCM 0x20000000) sont locales à chaque cœur : exemptées ;
- les octets chargés en MRAM (adresses de chargement des segments, ``readelf -l``) restent dans les bornes de
  ``carte.py`` (importées, pas recopiées) et ne se recouvrent pas.

    python scripts/board/dual_mem_check.py [--hp ELF] [--he ELF]
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
PARTAGEE = ".bss.dual_shared"
TCM = [(0x01000000, 0x01100000), (0x20000000, 0x20200000)]  # ITCM/DTCM : privées à chaque cœur
MRAM_DEBUT = 0x80000000


def _bornes_carte() -> tuple[int, int]:
    spec = importlib.util.spec_from_file_location("carte_flash", Path(__file__).with_name("carte.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return MRAM_DEBUT, m.MRAM_FIN


def _readelf(*args: str) -> str:
    return subprocess.run(["arm-none-eabi-readelf", "-W", *args], capture_output=True, text=True, check=True).stdout


def lire_elf(elf: Path) -> dict:
    """Sections ALLOC (nom, adresse, taille) et plages chargées en MRAM (début, fin)."""
    sections = []
    for l in _readelf("-S", str(elf)).splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]{8})\s+[0-9a-f]+\s+([0-9a-f]+)\s+\S+\s+(\S*)", l)
        if m and "A" in m.group(4) and int(m.group(3), 16) > 0:
            sections.append((m.group(1), int(m.group(2), 16), int(m.group(3), 16)))
    mram = []
    for l in _readelf("-l", str(elf)).splitlines():
        m = re.match(r"\s*LOAD\s+0x\w+\s+0x\w+\s+(0x\w+)\s+(0x\w+)", l)
        if m and int(m.group(2), 16) > 0 and int(m.group(1), 16) >= MRAM_DEBUT:
            a = int(m.group(1), 16)
            mram.append((a, a + int(m.group(2), 16)))
    return {"sections": sections, "mram": mram}


def _tcm(a: int, b: int) -> bool:
    return any(d <= a and b <= f for d, f in TCM)


def verifier(hp: dict, he: dict, bornes: tuple[int, int]) -> list[str]:
    """Liste des erreurs (vide si tout va bien). Entrées : {"sections": [(nom, adr, taille)], "mram": [(deb, fin)]}."""
    err = []
    partagees = {}
    for cote, img in (("HP", hp), ("HE", he)):
        s = [x for x in img["sections"] if x[0] == PARTAGEE]
        if len(s) != 1:
            err.append(f"{cote} : {len(s)} section {PARTAGEE} (attendu : 1)")
        else:
            partagees[cote] = s[0][1:]
        for d, f in img["mram"]:
            if d < bornes[0] or f > bornes[1]:
                err.append(f"{cote} : MRAM 0x{d:08X}-0x{f:08X} hors des bornes 0x{bornes[0]:08X}-0x{bornes[1]:08X}")
    if len(partagees) == 2 and partagees["HP"] != partagees["HE"]:
        err.append(f"{PARTAGEE} diffère : HP {partagees['HP']} contre HE {partagees['HE']}")
    for n1, a1, t1 in hp["sections"]:
        for n2, a2, t2 in he["sections"]:
            if n1 == PARTAGEE and n2 == PARTAGEE:
                continue
            if _tcm(a1, a1 + t1) and _tcm(a2, a2 + t2):
                continue
            if a1 < a2 + t2 and a2 < a1 + t1:
                err.append(f"recouvrement VMA : HP {n1} 0x{a1:08X}+0x{t1:X} et HE {n2} 0x{a2:08X}+0x{t2:X}")
    for d1, f1 in hp["mram"]:
        for d2, f2 in he["mram"]:
            if d1 < f2 and d2 < f1:
                err.append(f"recouvrement MRAM : HP 0x{d1:08X}-0x{f1:08X} et HE 0x{d2:08X}-0x{f2:08X}")
    return err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hp", default=str(RACINE / "build/pipeline_dual_hp/pipeline_dual_hp.axf"))
    ap.add_argument("--he", default=str(RACINE / "artifacts/firmware/bicoeur-512-fond12-v2-2026-12-16/pipeline_dual_he.axf"))  # HE v2 archivé (--he pour un autre)
    a = ap.parse_args()
    err = verifier(lire_elf(Path(a.hp)), lire_elf(Path(a.he)), _bornes_carte())
    for e in err:
        print("ERREUR", e)
    print("dual_mem_check :", "ÉCHEC" if err else "OK (aucun recouvrement)")
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
