#!/usr/bin/env python3
# Prépare le MegaDetector officiel (MDv6-YOLOv10-c, poids non modifiés) pour l'export vers l'Ethos-U55.
#
# 1. télécharge les poids publiés par PyTorch-Wildlife et contrôle leur empreinte (mountain.yolov10.poids_officiels) ;
# 2. exporte un ONNX à entrée NCHW dans [0, 1] qui s'arrête aux six sorties brutes de la branche one-to-one
#    (mountain.yolov10) : le seuillage, le DFL et le calcul des boîtes restent sur le M55 ;
# 3. remplace les Slice sur les canaux par des Split, que le fork aidge-tosa-fork sait convertir
#    (scripts/npu/onnx_slices_to_split.py).
#
# Le modèle n'est ni réentraîné ni modifié (consigne du porteur). La suite se fait dans l'image Aidge :
#   python scripts/npu/sdk_export_report.py --onnx models/detector/MDV6-yolov10-c_brut_320.onnx --size 320 \
#       --calib data/samples --target hp --verify
#
# Demande torch, ultralytics, onnx et onnxslim :
#   python scripts/detector/export_onnx_npu.py [--size 320] [--cls-floor 8]
import argparse
import subprocess
import sys

from mountain import config, paths
from mountain.yolov10 import NOMS_SORTIES, RawOutputs, charger_fusionne, export_onnx, poids_officiels


def main():
    ap = argparse.ArgumentParser(description="MDv6-YOLOv10-c officiel -> ONNX aux sorties brutes pour le NPU")
    ap.add_argument("--size", type=int, default=config.detector()["model"]["target_input_size"],
                    help="côté de l'entrée carrée (défaut : target_input_size de configs/detector.yaml)")
    ap.add_argument("--cls-floor", type=float, default=0.0,
                    help="plancher des logits de classe, 0 pour aucun (voir mountain.yolov10.RawOutputs)")
    args = ap.parse_args()

    detecteur = charger_fusionne(poids_officiels())
    parametres = sum(p.numel() for p in detecteur.parameters())
    sortie = paths.detector_onnx_npu(args.size, args.cls_floor)
    brut = sortie.with_name(sortie.stem + "_slices.onnx")
    export_onnx(RawOutputs(detecteur, args.cls_floor).eval(), args.size, brut)
    subprocess.run([sys.executable, str(paths.SCRIPTS / "npu" / "onnx_slices_to_split.py"), str(brut), str(sortie)],
                   check=True)
    brut.unlink()
    print(f"{sortie} : {parametres:,} paramètres, sorties {NOMS_SORTIES}")


if __name__ == "__main__":
    main()
