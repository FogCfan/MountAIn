"""Analyse des phases d'un reset du HE seul (scripts/board/r2_phases.py, R2 / REQ-035)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "board"))
from r2_phases import analyser, bilan  # noqa: E402

BASE = {"he_boot": 4, "he_ready": 1, "he_ready_boot": 4, "he_classified": 100}


def e(dt, boot=4, ready=1, rboot=4, cls=100):
    return {"dt": dt, "he_boot": boot, "he_ready": ready, "he_ready_boot": rboot, "he_classified": cls}


def test_reprise_nominale_phases_separees():
    serie = [e(0.3), e(0.9, 5, 0, 4), e(1.2, 5, 0, 4), e(1.5, 5, 1, 5), e(1.8, 5, 1, 5, 102)]
    r = analyser(BASE, serie)
    assert r["etat"] == "repris" and r["tenue"]
    assert r["plateforme_s"] == 0.9 and r["modele_s"] == 0.6 and r["republication_s"] == 0.3 and r["reprise_s"] == 1.8


def test_he_ready_herite_ne_compte_pas_comme_pret():
    # he_ready reste à 1 depuis l'ancien démarrage : sans he_ready_boot == he_boot, le HE n'est pas prêt
    r = analyser(BASE, [e(0.5, 5, 1, 4), e(1.0, 5, 1, 4)])
    assert r["etat"].startswith("main() atteint") and not r["tenue"] and r["modele_s"] is None


def test_bloque_avant_main():
    r = analyser(BASE, [e(1.0), e(5.0), e(15.0)])
    assert r["etat"].startswith("bloqué avant main()") and r["reprise_s"] is None and not r["tenue"]


def test_lent_et_bilan():
    lent = analyser(BASE, [e(1.0, 5, 1, 5), e(2.4, 5, 1, 5, 101)])
    assert lent["reprise_s"] == 2.4 and not lent["tenue"]
    ok = analyser(BASE, [e(1.0, 5, 1, 5, 101)])
    assert bilan([{"phases": ok}] * 10)["valide"]
    assert not bilan([{"phases": ok}] * 9 + [{"phases": lent}])["valide"]
