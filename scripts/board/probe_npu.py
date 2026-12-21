#!/usr/bin/env python3
# Compare couche par couche ce que calcule le NPU de la carte à ce que rend le modèle de référence TOSA
# (cf. REQ-017, REQ-018, REQ-020). Les sorties du détecteur s'écartent sur la carte de celles du modèle de
# référence (voir REQ-017, REQ-018) : ce script dit à partir de quelle couche.
#
# Trois étapes :
#
#   1. dans l'image docker/aidge/, exporter le détecteur avec des tenseurs internes en sorties (« sondes ») et
#      faire calculer toutes les sorties par le modèle de référence TOSA sur l'image d'essai :
#          python scripts/npu/sdk_eval_detector.py … --taps /layers.0/act/Mul_output_0 … \
#              --probe-image exports/npu/<essai>/selftest_320.rgb --out exports/npu/<sondes>
#   2. compiler cpp/pipeline_runner avec ce détecteur, la même image d'essai et -DPIPELINE_PROBE=ON (les sondes
#      agrandissent l'arène du détecteur : -DPIPELINE_ARENA, -DCLASSIFIER_ARENA), puis flasher ;
#   3. ce script lit g_probe et chaque tenseur par la J-Link, et le compare à probe_reference.npz :
#          source scripts/board/env.sh
#          python scripts/board/probe_npu.py --build build/<firmware> --export exports/npu/<sondes>
#
# Les tenseurs sont appariés par leur forme ; quand plusieurs ont la même, par le plus petit écart. La carte
# n'est pas modifiée : lectures seules.
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

from selftest_chain import lire, symboles

from mountain import carte

MAGIC = 0x50B0BE5D
PAR_TENSEUR = 16   # ProbeTensor : adresse, hauteur, largeur, canaux


def main():
    ap = argparse.ArgumentParser(description="Sorties du détecteur, sondes comprises : carte contre référence TOSA")
    ap.add_argument("--build", type=Path, required=True, help="dossier de build du firmware (-DPIPELINE_PROBE=ON)")
    ap.add_argument("--export", type=Path, required=True, help="export du détecteur avec probe_reference.npz")
    ap.add_argument("--device", default="AE722F80F55D5_HP", help="cible J-Link")
    ap.add_argument("--dumps", type=Path, help="dossier où garder les tenseurs lus ; s'il les contient déjà, la "
                                               "comparaison est rejouée sans la carte")
    ap.add_argument("--out", type=Path, help="écrit ici le bilan (JSON)")
    args = ap.parse_args()

    reference = np.load(args.export / "probe_reference.npz")
    attendues = [reference[f"sortie_{i}"][0] for i in range(int(reference["nombre"]))]
    noms = [str(n) for n in reference["noms"]]
    table = symboles(args.build / "pipeline_runner.axf")
    if "g_probe" not in table:
        sys.exit("ce firmware n'a pas de sondes : le compiler avec -DPIPELINE_PROBE=ON")

    index = args.dumps / "g_probe.bin" if args.dumps else None
    if index is not None and index.exists():
        entete = index.read_bytes()
    else:
        entete = lire(args.device, [("g_probe", *table["g_probe"])])[0]["g_probe"]
    magic, nombre = struct.unpack_from("<Ii", entete, 0)
    if magic != MAGIC:
        sys.exit(f"table des sondes non remplie (repère 0x{magic:08X}) : le firmware a-t-il démarré ?")
    tenseurs = [struct.unpack_from("<I3i", entete, 8 + PAR_TENSEUR * i) for i in range(nombre)]
    zones = [(f"sonde_{i}", adresse, h * w * c) for i, (adresse, h, w, c) in enumerate(tenseurs)]
    if index is not None and all((args.dumps / f"{nom}.bin").exists() for nom, _, _ in zones):
        lus = {nom: (args.dumps / f"{nom}.bin").read_bytes() for nom, _, _ in zones}
    else:
        lus = lire(args.device, zones)[0]
        if args.dumps:
            args.dumps.mkdir(parents=True, exist_ok=True)
            index.write_bytes(entete)
            for nom, octets in lus.items():
                (args.dumps / f"{nom}.bin").write_bytes(octets)

    print(f"{nombre} sorties sur la carte, {len(attendues)} dans la référence")
    lignes, libres = [], set(range(len(attendues)))
    for i, (adresse, h, w, c) in enumerate(tenseurs):
        carte = np.frombuffer(lus[f"sonde_{i}"], dtype=np.int8).reshape(h, w, c).astype(np.int32)
        candidats = [(float(np.abs(carte - attendues[j]).mean()), j) for j in sorted(libres)
                     if attendues[j].shape == (h, w, c)]
        if not candidats:
            print(f"  sortie {i} de forme {h} x {w} x {c} : aucune de cette forme dans la référence")
            continue
        _, j = min(candidats)
        libres.discard(j)
        ecart = carte - attendues[j]
        absolu = np.abs(ecart)
        lignes.append({"nom": noms[j] if j < len(noms) else f"sortie_{j}", "ordre_export": j, "forme": [h, w, c],
                       "adresse": f"0x{adresse:08X}", "codes": int(ecart.size),
                       "differents_pct": round(100 * float((absolu > 0).mean()), 3),
                       "ecart_moyen": round(float(absolu.mean()), 4), "ecart_signe": round(float(ecart.mean()), 4),
                       "ecart_max": int(absolu.max()),
                       "a_1_pres_pct": round(100 * float((absolu <= 1).mean()), 3),
                       "homonymes": len(candidats) - 1})
    for l in sorted(lignes, key=lambda l: l["ordre_export"]):
        h, w, c = l["forme"]
        print(f"  {l['nom'][:44]:<44} {h:>3} x {w:<3} x {c:<3} : {l['differents_pct']:7.3f} % des codes diffèrent, "
              f"écart moyen {l['ecart_moyen']:.4f} (signé {l['ecart_signe']:+.4f}), maximal {l['ecart_max']}"
              + (f" ; {l['homonymes']} autre(s) de même forme" if l["homonymes"] else ""))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(lignes, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    with carte.verrou("sondes du NPU (probe_npu.py)"):
        sys.exit(main())
