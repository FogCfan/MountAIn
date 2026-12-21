#!/usr/bin/env python3
"""Diagnostic « tenseur qui comprime les scores en int8 » (annexe Qualité), sur PC.

Pour chaque image, passe le graphe flottant ``sondes.onnx`` (onnxruntime) et le modèle de référence TOSA int8
(``model.tosa``) d'un export fait avec ``sdk_eval_detector.py --taps …``, puis compare tenseur par tenseur
(déquantifié) : corrélation de Pearson, erreur relative (norme L2 de l'écart / norme du flottant), rapport des
maxima et, pour les tenseurs d'attention, rapport des écarts-types. Les sorties sont rapprochées de l'ONNX par
leur ordre (celui de l'export, comme scripts/board/probe_npu.py).

Usage : python scripts/detector/diag_sondes_psa.py --export exports/npu/qualite-640-2026-12-19-sondes640 --taille 640
            --images marmotte/101953828 renard/12882007 [--out artifacts/res/_c118/diag640.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "scripts" / "npu"))

from mountain import chain  # noqa: E402
from mountain.preprocess import board_view  # noqa: E402


def vers_nchw(brut, forme):
    """Met un tenseur de sortie TOSA (NHWC ou déjà NCHW) à la forme NCHW du flottant."""
    b = np.asarray(brut)
    if b.shape == tuple(forme):
        return b
    if b.ndim == 4 and b.transpose(0, 3, 1, 2).shape == tuple(forme):
        return b.transpose(0, 3, 1, 2)
    if b.size == int(np.prod(forme)):
        return b.reshape(forme)
    raise ValueError(f"forme {b.shape} incompatible avec {tuple(forme)}")


def metriques(fl, i8):
    a, b = fl.astype(np.float64).ravel(), i8.astype(np.float64).ravel()
    return {"corr": round(float(np.corrcoef(a, b)[0, 1]), 5),
            "err_rel": round(float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)), 4),
            "max_fl": round(float(a.max()), 3), "max_i8": round(float(b.max()), 3),
            "std_i8/std_fl": round(float(b.std() / max(a.std(), 1e-12)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--taille", type=int, required=True)
    ap.add_argument("--dataset", type=Path, default=RACINE / "data/datasets/inat/faune")
    ap.add_argument("--images", nargs="+", required=True, help="sous-chaînes de noms d'image")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    import onnxruntime as ort
    import tosa_reference_model

    io = json.loads((a.export / "model_io.json").read_text(encoding="utf-8"))
    opt = ort.SessionOptions()
    opt.log_severity_level = 3
    sess = ort.InferenceSession(str(a.export / "sondes.onnx"), opt, providers=["CPUExecutionProvider"])
    noms = [o.name for o in sess.get_outputs()]
    modele = (a.export / "model.tosa").read_bytes()
    boites = {}
    for l in (a.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(l)
        boites[e["image_entiere"]] = e["boite_entiere"]
    resultat = {}
    for cle in a.images:
        nom = next(n for n in boites if cle.replace("/", "\\") in n or cle in n)
        vue, _ = board_view(a.dataset / nom, a.taille, boites[nom])
        fl = sess.run(None, {sess.get_inputs()[0].name: (vue.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]})
        sorties, statut = tosa_reference_model.run(modele, [np.ascontiguousarray(chain.image_codes(vue, io))],
                                                   verbosity="LOW")
        assert statut.name == "TOSA_VALID", statut
        # model_io.json liste des sorties en plus (échelle 0) derrière celles du modèle : on garde les premières
        assert len(sorties) == len(fl) <= len(io["outputs"]), (len(sorties), len(fl), len(io["outputs"]))
        lignes = []
        for k, (n, f, s) in enumerate(zip(noms, fl, sorties)):
            q = vers_nchw(s, f.shape).astype(np.float32) * io["outputs"][k]["dequantize_scale"]
            m = metriques(f, q)
            m.update(tenseur=n, forme=list(f.shape), pas=round(float(io["outputs"][k]["dequantize_scale"]), 5),
                     codes_max=int(np.abs(np.asarray(s)).max()))
            lignes.append(m)
        resultat[nom] = lignes
        print(f"\n== {nom} ({a.taille})")
        for m in lignes:
            print(f"{m['tenseur'][-48:]:48s} {str(m['forme']):18s} corr {m['corr']:.4f} err {m['err_rel']:.3f} "
                  f"max {m['max_fl']:8.2f}->{m['max_i8']:8.2f} std× {m['std_i8/std_fl']:.2f} pas {m['pas']} cmax {m['codes_max']}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(resultat, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
