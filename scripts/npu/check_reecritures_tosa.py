#!/usr/bin/env python3
# Contrôle des réécritures que nos exports appliquent au graphe quantifié avant le TOSA :
#   * scripts/npu/silu_table.py : chaque SiLU en une seule table ;
#   * scripts/npu/rescale_maxpool.py : le changement d'échelle placé derrière des max-pools, ramené devant eux.
# Aucune ne doit changer un seul code : un modèle exporté avec elles doit rendre, par le modèle de référence
# TOSA, exactement les mêmes codes int8 que le même modèle exporté sans.
#
# Deux usages, dans l'image docker/aidge/ (dépôts du porteur en tête du PYTHONPATH, voir sdk_export_report.py) :
#
#   python scripts/npu/check_reecritures_tosa.py [--out exports/npu/check_reecritures_tosa]
#       fabrique un petit réseau à trois SiLU, une connexion résiduelle et un SPPF (max-pools en cascade puis
#       concaténation), l'exporte deux fois par le SDK (sans puis avec les réécritures), compare les sorties
#       TOSA sur des entrées tirées au hasard, et affiche ce qu'en dit Vela dans les deux cas ;
#
#   python scripts/npu/check_reecritures_tosa.py --compare <export A> <export B>
#       compare de la même façon deux exports existants du même modèle (model.tosa, model_io.json), par exemple
#       ceux de sdk_eval_detector.py sans et avec --silu-table --rescale-maxpool.
#
# Sortie : OK ou ÉCART ; code de retour 0 ou 1.
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def sorties_tosa(dossier, entrees):
    import tosa_reference_model

    tosa = (Path(dossier) / "model.tosa").read_bytes()
    resultats = []
    for codes in entrees:
        sorties, statut = tosa_reference_model.run(tosa, [np.ascontiguousarray(codes)], verbosity="LOW")
        if statut.name != "TOSA_VALID":
            raise RuntimeError(f"{dossier} : modèle de référence TOSA : {statut.name}")
        resultats.append([np.asarray(s) for s in sorties])
    return resultats


def comparer(a, b, nombre, graine):
    """Compare model.tosa de deux exports sur des entrées int8 au hasard. Rend le nombre de codes différents."""
    io = json.loads((Path(a) / "model_io.json").read_text(encoding="utf-8"))
    _, c, h, w = io["input"]["shape_nchw"]
    tirage = np.random.default_rng(graine)
    # Moitié bruit uniforme sur toute la plage, moitié bruit lissé : les codes internes couvrent ainsi leur plage
    entrees = []
    for i in range(nombre):
        bruit = tirage.integers(-128, 128, size=(1, h, w, c))
        if i % 2:
            bruit = (bruit + np.roll(bruit, 1, 1) + np.roll(bruit, 1, 2) + np.roll(bruit, (1, 1), (1, 2))) // 4
        entrees.append(bruit.astype(np.int8))
    differents = total = 0
    pire = 0
    for sa, sb in zip(sorties_tosa(a, entrees), sorties_tosa(b, entrees)):
        if len(sa) != len(sb):
            raise RuntimeError(f"{len(sa)} sorties d'un côté, {len(sb)} de l'autre")
        for x, y in zip(sa, sb):
            ecart = np.abs(x.astype(np.int32) - y.astype(np.int32))
            differents += int((ecart > 0).sum())
            total += ecart.size
            pire = max(pire, int(ecart.max()))
    print(f"{nombre} entrées, {total} codes de sortie comparés : {differents} différents, écart maximal {pire}")
    return differents


def resume_vela(dossier):
    """Quelques colonnes du résumé de Vela (output/*_summary_*.csv), si présent."""
    for chemin in sorted((Path(dossier) / "output").glob("*summary*.csv")):
        with open(chemin, encoding="utf-8") as f:
            ligne = next(csv.DictReader(f))
        return {k: ligne[k] for k in ("inference_time", "sram_memory_used", "off_chip_flash_memory_used",
                                      "cpu_operators", "npu_operators") if k in ligne}
    return {}


def petit_reseau(chemin, graine=0):
    """Conv-SiLU, Conv-SiLU (pas de 2), Conv-SiLU, addition résiduelle, SPPF (deux fois deux max-pools 1x5 et
    5x1, concaténés avec leur entrée), Conv : entrée [1, 3, 32, 32] dans [0, 1]."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    tirage = np.random.default_rng(graine)
    noeuds, poids = [], []

    def conv(nom, entree, c_in, c_out, noyau, pas=1):
        w = tirage.normal(0, 1.5 / np.sqrt(c_in * noyau * noyau), (c_out, c_in, noyau, noyau)).astype(np.float32)
        b = tirage.normal(0, 0.3, c_out).astype(np.float32)
        poids.extend([numpy_helper.from_array(w, f"{nom}.w"), numpy_helper.from_array(b, f"{nom}.b")])
        noeuds.append(helper.make_node("Conv", [entree, f"{nom}.w", f"{nom}.b"], [f"{nom}_out"], name=nom,
                                       kernel_shape=[noyau, noyau], strides=[pas, pas], pads=[noyau // 2] * 4))
        return f"{nom}_out"

    def silu(nom, entree):
        noeuds.append(helper.make_node("Sigmoid", [entree], [f"{nom}_sig"], name=f"{nom}_sigmoid"))
        noeuds.append(helper.make_node("Mul", [entree, f"{nom}_sig"], [f"{nom}_out"], name=f"{nom}_mul"))
        return f"{nom}_out"

    x = silu("act0", conv("conv0", "input", 3, 8, 3))
    y = silu("act1", conv("conv1", x, 8, 8, 3, pas=2))
    z = silu("act2", conv("conv2", y, 8, 8, 1))
    noeuds.append(helper.make_node("Add", [y, z], ["somme"], name="add"))
    branches, courant = ["somme"], "somme"
    for i in range(4):
        noyau, marges = ([1, 5], [0, 2, 0, 2]) if i % 2 == 0 else ([5, 1], [2, 0, 2, 0])
        noeuds.append(helper.make_node("MaxPool", [courant], [f"pool{i}"], name=f"pool{i}", kernel_shape=noyau,
                                       strides=[1, 1], pads=marges))
        courant = f"pool{i}"
        if i % 2:
            branches.append(courant)
    noeuds.append(helper.make_node("Concat", branches, ["sppf"], name="concat", axis=1))
    conv("conv3", "sppf", 24, 4, 1)
    graphe = helper.make_graph(
        noeuds, "petit_silu", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("conv3_out", TensorProto.FLOAT, [1, 4, 16, 16])], poids)
    modele = helper.make_model(graphe, opset_imports=[helper.make_opsetid("", 13)])
    modele.ir_version = 8
    onnx.checker.check_model(modele)
    onnx.save(modele, str(chemin))
    return [1, 3, 32, 32]


def exporter_deux_fois(out):
    import aidge_core
    from sdk_commun import GrapheFlottant, sdk

    import rescale_maxpool
    import silu_table

    aidge_core.Log.set_console_level(aidge_core.Level.Error)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "petit_silu.onnx"
    dims = petit_reseau(onnx_path)
    arrays = [np.random.default_rng(i).random(dims, dtype=np.float32) for i in range(16)]
    GrapheFlottant(onnx_path, dims).installer()
    sdk.export_model(onnx_path, out / "sans", dims, arrays, nb_samples=len(arrays), verify_tosa=True, target="hp")
    silu, rescale = silu_table.installer(), rescale_maxpool.installer()
    sdk.export_model(onnx_path, out / "avec", dims, arrays, nb_samples=len(arrays), verify_tosa=True, target="hp")
    print(f"SiLU remplacés par une table : {silu['silu']} (3 attendus)")
    print(f"changements d'échelle ramenés devant des max-pools : {rescale['rescale']} (1 attendu)")
    return out / "sans", out / "avec", silu["silu"] == 3 and rescale["rescale"] == 1


def main():
    ap = argparse.ArgumentParser(description="Réécritures du graphe quantifié : mêmes codes TOSA avec et sans")
    ap.add_argument("--compare", type=Path, nargs=2, metavar=("A", "B"), help="deux exports du même modèle")
    ap.add_argument("--out", type=Path, default=Path("exports/npu/check_reecritures_tosa"))
    ap.add_argument("-n", type=int, default=8, help="entrées tirées au hasard")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.compare:
        a, b, remplaces = *args.compare, True
    else:
        a, b, remplaces = exporter_deux_fois(args.out)
    differents = comparer(a, b, args.n, args.seed)
    for nom, dossier in (("A", a), ("B", b)):
        print(f"Vela, {nom} ({dossier}) : {resume_vela(dossier)}")
    ok = remplaces and differents == 0
    print("OK" if ok else "ÉCART")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
