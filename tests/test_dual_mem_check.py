"""Contrôle de recouvrement des deux images HP/HE, sur des listes synthétiques (sans ELF ni carte)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("dual_mem_check",
                                               Path(__file__).resolve().parents[1] / "scripts/board/dual_mem_check.py")
dmc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dmc)

BORNES = dmc._bornes_carte()
PART = (".bss.dual_shared", 0x02340000, 0x20)


def image(*sections, mram=((0x80008000, 0x801EB3E0),)):
    return {"sections": [PART, *sections], "mram": list(mram)}


def cas_t1():
    hp = image((".bss.sram1", 0x08000000, 0x200000), (".vectors.itcm", 0x01000000, 0x7C0))
    he = image((".bss.sram1", 0x08200000, 0x80000), (".vectors.itcm", 0x01000000, 0x7C0),
               mram=((0x80300000, 0x803CB0F0),))
    return hp, he


def test_cas_t1_passe():
    assert dmc.verifier(*cas_t1(), BORNES) == []


def test_recouvrement_sram_echoue():
    hp, he = cas_t1()
    he["sections"].append((".bss.sram1b", 0x081FFF00, 0x1000))
    assert any("recouvrement VMA" in e for e in dmc.verifier(hp, he, BORNES))


def test_recouvrement_mram_echoue():
    hp, he = cas_t1()
    he["mram"] = [(0x801E0000, 0x80200000)]
    assert any("recouvrement MRAM" in e for e in dmc.verifier(hp, he, BORNES))


def test_mram_hors_bornes_echoue():
    hp, he = cas_t1()
    he["mram"] = [(0x80300000, BORNES[1] + 1)]
    assert any("hors des bornes" in e for e in dmc.verifier(hp, he, BORNES))


def test_zone_partagee_a_adresse_differente_echoue():
    hp, he = cas_t1()
    he["sections"][0] = (".bss.dual_shared", 0x02340040, 0x20)
    assert any("diffère" in e for e in dmc.verifier(hp, he, BORNES))
