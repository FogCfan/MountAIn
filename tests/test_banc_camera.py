"""Banc caméra (scripts/board/banc_camera.py) sans carte : plan, calibration mathématique et rapport, sur données
factices."""

import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "board"))
import banc_camera as bc  # noqa: E402


def jeu_factice(tmp_path):
    """Un jeu « faune » (2 espèces × 3 images, licences libres et une non libre) et des pièges (2 vides, 1 animal)."""
    faune = tmp_path / "faune"
    lignes = []
    for espece in ("blaireau", "renard"):
        (faune / "test" / espece).mkdir(parents=True, exist_ok=True)
        for i, licence in enumerate(("cc0", "cc-by", "cc-by-sa")):
            fichier = f"test\\{espece}\\{i}.jpg"
            Image.new("RGB", (400, 300), (10 * i, 120, 60)).save(faune / fichier.replace("\\", "/"))
            lignes.append({"fichier": fichier, "ensemble": "test", "espece": espece, "licence": licence,
                           "attribution": "auteur", "x1": 50, "y1": 40, "x2": 250, "y2": 190})
    lignes.append({"fichier": "train\\x.jpg", "ensemble": "train", "espece": "renard", "licence": "cc0",
                   "attribution": "auteur", "x1": 0, "y1": 0, "x2": 10, "y2": 10})
    with open(faune / "sources.csv", "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(lignes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(lignes)

    pieges = tmp_path / "pieges"
    pieges.mkdir()
    entrees = [{"image_entiere": f"images/v{i}.JPG", "largeur": 400, "hauteur": 300, "boites": [],
                "espece": None, "licence": "CDLA-Permissive-1.0"} for i in range(2)]
    entrees.append({"image_entiere": "images/a.JPG", "largeur": 400, "hauteur": 300, "boites": [[1, 1, 9, 9]],
                    "espece": None, "licence": "CDLA-Permissive-1.0"})
    (pieges / "images").mkdir()
    for e in entrees:
        Image.new("RGB", (400, 300), (30, 30, 30)).save(pieges / e["image_entiere"])
    (pieges / "frames.jsonl").write_text("\n".join(json.dumps(e) for e in entrees), encoding="utf-8")
    return faune, pieges


def test_plan_presentations(tmp_path):
    faune, pieges = jeu_factice(tmp_path)
    out = tmp_path / "run"
    bc.cmd_plan(Namespace(dataset=faune, pieges=pieges, out=out, tailles=[24, 32, 48, 96, 192],
                          par_espece=2, vides=2, seed=0))
    meta, entrees = bc.lire_plan(out)
    animaux = [e for e in entrees if not e["vide"]]
    assert len(animaux) == 2 * 2 * 5
    assert {e["taille_cible"] for e in animaux} == {24, 32, 48, 96, 192}
    assert {e["licence"] for e in animaux} <= {"cc0", "cc-by", "cc-by-sa"}   # la licence non libre est écartée
    for e in animaux:
        x1, y1, x2, y2 = e["boite_ecran"]
        assert max(x2 - x1, y2 - y1) == pytest.approx(e["cote_ecran_px"], abs=0.06)   # arrondi à 0,1 px
        assert e["cote_ecran_px"] == pytest.approx(e["taille_cible"] * bc.CADRE / bc.ENTREE, abs=0.06)
        assert (x1 + x2) / 2 == pytest.approx(meta["ecran"][0] / 2)   # boîte centrée sur le carré
        assert (y1 + y2) / 2 == pytest.approx(meta["ecran"][1] / 2)
        assert (out / e["photo"]).exists()
    vides = [e for e in entrees if e["vide"]]
    assert sum(e["photo"] is None for e in vides) == 1               # un seul fond gris
    assert sum(e["photo"] is not None for e in vides) == 2           # images sans animal des pièges
    assert all("non vérifiée" in e["usage"] for e in vides if e["photo"] and "usage" in e)
    ids = [e["id"] for e in entrees]
    assert len(ids) == len(set(ids)) and "gris" in ids
    assert (out / "index.html").exists()


def test_rapport_resume(tmp_path):
    lignes = [
        {"id": "p1", "espece": "renard", "vide": False, "taille_cible": 24, "detecte": True,
         "espece_predite": "renard", "capture_ms": 20.0, "loop_ms": 80.0},
        {"id": "p2", "espece": "renard", "vide": False, "taille_cible": 24, "detecte": False,
         "espece_predite": None, "capture_ms": 22.0, "loop_ms": 82.0},
        {"id": "p3", "espece": "blaireau", "vide": False, "taille_cible": 192, "detecte": True,
         "espece_predite": "renard", "capture_ms": 21.0, "loop_ms": 81.0},
        {"id": "v1", "espece": None, "vide": True, "taille_cible": None, "detecte": True,
         "espece_predite": None, "capture_ms": 20.0, "loop_ms": 79.0},
        {"id": "v2", "espece": None, "vide": True, "taille_cible": None, "detecte": False,
         "espece_predite": None, "capture_ms": 20.0, "loop_ms": 79.0},
        {"id": "p4", "erreur": "lecture J-Link incomplète"},
    ]
    res = bc.resumer(lignes)
    assert res["par_taille"][24] == {"detectes": 1, "total": 2}
    assert res["animaux"] == {"detectes": 2, "total": 3}
    assert res["espece_correcte_si_detecte"] == {"detectes": 1, "total": 2}
    assert res["fausses_alarmes"] == {"detectes": 1, "total": 2}
    assert res["incomplets"] == 1
    assert "| 24 px | 1/2 (50.0 %) |" in bc.markdown(res, "resultats.jsonl")

    run = tmp_path / "run"
    run.mkdir()
    (run / "resultats.jsonl").write_text("\n".join(json.dumps(l) for l in lignes), encoding="utf-8")
    bc.cmd_rapport(Namespace(run=run, journal=False))
    assert (run / "rapport.md").read_text(encoding="utf-8").startswith("# Banc caméra")


def test_calibration_retrouve_l_affine():
    ecran = bc.ECRAN
    vraie = np.array([[0.43, 0.0], [0.0, -0.43], [10.0, 300.0]])   # miroir vertical : cas à ne pas rater
    grille = bc.grille_cadre(ecran, bc.CADRE)
    ordre = np.rot90(grille, 1, axes=(0, 1))[:, ::-1].reshape(-1, 2)   # une des 8 correspondances possibles
    coins = np.hstack([ordre, np.ones((len(ordre), 1))]) @ vraie
    x0, y0 = bc.origine(ecran, bc.CADRE)
    marqueur = np.array([x0 + bc.CADRE / 16, y0 + bc.CADRE / 16, 1.0]) @ vraie   # disque rouge sur la case (0, 0)
    matrice, residu, ecart = bc.ajuster(coins, marqueur[:2], ecran, bc.CADRE)
    assert residu < 1e-6 and ecart < 1e-6
    assert np.allclose(matrice, vraie, atol=1e-6)
    # le réglage nominal envoie le coin haut-gauche du carré vers (0, 0)
    assert bc.vers_entree([x0, y0, x0, y0], bc.matrice_nominale(ecran, bc.CADRE))[:2] == pytest.approx([0, 0])
