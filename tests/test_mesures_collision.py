"""Journal des mesures : deux ``ajouter`` dans la même seconde ne s'écrasent pas (sans carte ni modèle)."""

from __future__ import annotations

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest

from mountain import paths

_SCRIPT = Path(paths.ROOT) / "scripts" / "bench" / "mesures.py"


@pytest.fixture
def mesures(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("mesures_sous_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = tmp_path / "mesures"
    monkeypatch.setattr(mod, "DOSSIER", d)
    # heure figée : toutes les écritures tombent dans la même seconde
    monkeypatch.setattr(mod.time, "strftime", lambda fmt, *a: "2026-12-16T10:00:00" if "T" in fmt else "20261216-100000")
    return mod


def _args(commande_titre: str) -> Namespace:
    return Namespace(sujet="collision-test", etiquette="PC", titre=commande_titre, qui="test", m=["x=1"], p=None,
                     commande="python -c pass", journal=None, note=None, source=None)


def test_deux_ajouter_meme_seconde_donnent_deux_fichiers(mesures):
    assert mesures.ajouter(_args("premier")) == 0
    assert mesures.ajouter(_args("second")) == 0
    fichiers = sorted(p.name for p in mesures.DOSSIER.glob("*.json"))
    assert fichiers == ["20261216-100000-collision-test-2.json", "20261216-100000-collision-test.json"]
    titres = {json.loads((mesures.DOSSIER / f).read_text(encoding="utf-8"))["titre"] for f in fichiers}
    assert titres == {"premier", "second"}
    # TABLEAU.md lit tous les fichiers
    assert len(mesures.charger("collision-test")) == 2
    assert (mesures.DOSSIER / "TABLEAU.md").exists()
