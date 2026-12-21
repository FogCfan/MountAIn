#!/usr/bin/env python3
# Exporte le classifieur MobileNetV2 par la chaîne du SDK du porteur et mesure ce que coûte la quantification
# (cf. REQ-016, REQ-019, REQ-020, REQ-025).
#
# Entrée : un dossier d'entraînement de scripts/classifier/train_mobilenetv2.py (model.onnx, classes.json) et le
# jeu d'images dont il vient. Par rapport à sdk_export_report.py, ce script :
#   * calibre sur des images d'entraînement tirées à parts égales par espèce ;
#   * passe au SDK le nom des classes, top_k et la marge de recadrage, que les firmwares lisent dans
#     model_io.hpp (model::params) ;
#   * mesure le top-1 du graphe flottant et du graphe int8 sur l'ensemble de test, avec le pré-traitement de
#     l'entraînement (mountain.preprocess.classifier_crop_input), et l'écart entre leurs logits, par classe ;
#     avec --split val, la mesure se fait sur la validation (result_val.json) : c'est elle qui sert à choisir
#     entre plusieurs entraînements, le test n'étant lu que pour le modèle retenu ;
#   * contrôle que le modèle compilé par Vela n'a que l'opérateur Ethos-U, et compare MRAM et SRAM aux budgets.
#
# À lancer dans l'image docker/aidge/, dépôts du porteur en tête du PYTHONPATH (voir sdk_export_report.py) :
#   python scripts/npu/sdk_export_classifier.py --run <nom de l'entraînement> --target he --verify
#
# Sans onnxruntime (absent de l'image), les sorties flottantes sont calculées par Aidge sur le même ONNX.
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import yaml

from sdk_commun import GrapheFlottant, aidge_core, resume_vela, sdk

from mountain import paths
from mountain.chain import codes_avec_miroir
from mountain.preprocess import classifier_crop_input


def main():
    ap = argparse.ArgumentParser(description="Classifieur MobileNetV2 -> Ethos-U55 par le SDK, avec le top-1 int8")
    ap.add_argument("--run", type=Path, required=True,
                    help="dossier d'entraînement (model.onnx, classes.json), ou son nom sous models/classifier_mobilenetv2/")
    ap.add_argument("--config", type=Path, default=paths.CLASSIFIER_MBV2_CONFIG)
    ap.add_argument("--target", choices=sorted(sdk.TARGETS), default="he")
    ap.add_argument("--clipping", default="MSE", choices=["MAX", "MSE", "AA", "KL"])
    ap.add_argument("--calib-per-class", type=int, help="défaut : calibration.per_class de la configuration")
    ap.add_argument("--flip", action="store_true",
                    help="mesure aussi le graphe int8 sur la demi-somme des codes de l'imagette et de son miroir, "
                         "comme le firmware -DPIPELINE_FLIP=ON (deux inférences par imagette)")
    ap.add_argument("--split", choices=["test", "val"], default="test", help="ensemble mesuré (défaut : test)")
    ap.add_argument("--max-test", type=int, help="nombre d'images mesurées, tirées au hasard (défaut : toutes)")
    ap.add_argument("--fond", type=Path, metavar="DOSSIER",
                    help="négatifs « fond » (manifeste.json de recolter_fond2.py) ajoutés à la calibration (classe « fond »)")
    ap.add_argument("--fond-calib", type=int, default=20, help="imagettes « fond » d'entraînement en calibration (défaut 20)")
    ap.add_argument("--extras", type=Path, metavar="NPZ",
                    help="tableau x (N, 3, taille, taille) d'entrées en plus : leurs codes int8 (demi-somme avec le "
                         "miroir) vont dans codes_miroir.npz avec ceux de l'ensemble mesuré")
    ap.add_argument("--out", type=Path, help="défaut : exports/npu/sdk_<nom>_<cible>")
    ap.add_argument("--verify", action="store_true", help="compare le TOSA au graphe Aidge (modèle de référence TOSA)")
    args = ap.parse_args()
    aidge_core.Log.set_console_level(aidge_core.Level.Error)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not args.run.is_dir():
        args.run = paths.CLASSIFIER_MBV2_DIR / args.run
    classes = json.loads((args.run / "classes.json").read_text(encoding="utf-8"))
    onnx_path = args.run / "model.onnx"
    taille = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))["taille"]
    par_classe = args.calib_per_class or cfg["calibration"]["per_class"]
    out = args.out or paths.EXPORT_NPU / f"sdk_{args.run.name}_{args.target}"
    dossier = paths.INAT_DATASETS / cfg["dataset"]["name"]

    with open(dossier / "sources.csv", encoding="utf-8") as f:
        lignes = [l for l in csv.DictReader(f) if l["espece"] in classes]   # le réservoir a d'autres espèces

    def tenseur(l):
        boite = tuple(float(l[k]) for k in ("x1", "y1", "x2", "y2"))
        return classifier_crop_input(dossier / l["fichier"], boite, taille, cfg["crop_margin"])

    # Calibration : images d'entraînement, autant par espèce, tirage reproductible
    tirage = random.Random(cfg["calibration"]["seed"])
    calibration = []
    for classe in classes:
        choix = sorted((l for l in lignes if l["ensemble"] == "train" and l["espece"] == classe), key=lambda l: l["fichier"])
        calibration += tirage.sample(choix, min(par_classe, len(choix)))
    arrays = [tenseur(l) for l in calibration]
    if args.fond:
        man = json.loads((args.fond / "manifeste.json").read_text(encoding="utf-8"))["imagettes"]
        choix = sorted((x for x in man if x["ensemble"] == "train"), key=lambda x: x["fichier"])
        for x in random.Random(cfg["calibration"]["seed"]).sample(choix, min(args.fond_calib, len(choix))):
            arrays.append(classifier_crop_input(args.fond / x["fichier"], (0.0, 0.0, 128.0, 128.0), taille, cfg["crop_margin"]))
        random.Random(cfg["calibration"]["seed"]).shuffle(arrays)
    else:
        tirage.shuffle(calibration)
        arrays = [tenseur(l) for l in calibration]
    print(f"{len(arrays)} images de calibration ({par_classe} par espèce), écrêtage {args.clipping}", flush=True)

    flottant = GrapheFlottant(onnx_path, [1, 3, taille, taille])
    flottant.installer()
    modele, _, _, io = sdk.export_model(
        onnx_path, out, [1, 3, taille, taille], arrays, nb_samples=len(arrays), clipping=args.clipping,
        verify_tosa=args.verify, target=args.target, model_name=args.run.name,
        # crop_margin : marge du recadrage de l'imagette (cpp/crop/), celle de l'entraînement (cf. REQ-013)
        params={"classes": classes, "top_k": min(3, len(classes)), "crop_margin": float(cfg["crop_margin"])})

    # Top-1 flottant et int8 sur l'ensemble de test (ou de validation)
    test = sorted((l for l in lignes if l["ensemble"] == args.split), key=lambda l: l["fichier"])
    if args.max_test and args.max_test < len(test):
        test = random.Random(0).sample(test, args.max_test)
    n = len(classes)
    confusion = {"flottant": np.zeros((n, n), dtype=np.int64), "int8": np.zeros((n, n), dtype=np.int64)}
    if args.flip:
        confusion["int8_miroir"] = np.zeros((n, n), dtype=np.int64)
    accord = 0
    sortie_codes = {"test": [], "vrai": []}
    echelle = io["outputs"][0]["dequantize_scale"]
    ecarts = []   # logits int8 déquantifiés moins logits flottants, une ligne par image
    marges = []   # (écart entre les deux plus grands codes int8, espèce juste), par image
    for i, l in enumerate(test):
        x = tenseur(l)
        logits = np.asarray(flottant(x)[0]).reshape(-1)
        codes = np.asarray(sdk.run_aidge(modele, sdk.quantize_input(x))[0]).reshape(-1)
        ecarts.append(codes.astype(np.float64) * echelle - logits)
        f, q = int(logits.argmax()), int(codes.argmax())
        vrai = classes.index(l["espece"])
        confusion["flottant"][vrai, f] += 1
        confusion["int8"][vrai, q] += 1
        if args.flip:
            miroir = np.ascontiguousarray(np.asarray(x)[..., ::-1])
            codes_miroir = np.asarray(sdk.run_aidge(modele, sdk.quantize_input(miroir))[0]).reshape(-1)
            confusion["int8_miroir"][vrai, int(codes_avec_miroir(codes, codes_miroir).argmax())] += 1
        accord += f == q
        if args.extras:
            miroir = np.ascontiguousarray(np.asarray(x)[..., ::-1])
            sortie_codes["test"].append(codes_avec_miroir(codes, np.asarray(sdk.run_aidge(modele, sdk.quantize_input(miroir))[0]).reshape(-1)))
            sortie_codes["vrai"].append(vrai)
        tries = np.sort(codes.astype(np.int64))
        marges.append((int(tries[-1] - tries[-2]), q == vrai))
        if (i + 1) % 200 == 0:
            print(f"  {args.split} : {i + 1}/{len(test)}", flush=True)

    def resume(c):
        rappels = np.diag(c) / np.maximum(c.sum(1), 1)
        return {"top1": round(float(np.trace(c) / c.sum()), 4), "moyenne_par_classe": round(float(rappels.mean()), 4),
                "par_classe": dict(zip(classes, (round(float(r), 4) for r in rappels))), "confusion": c.tolist()}

    if args.extras:
        extras = []
        for x in np.load(args.extras)["x"].astype(np.float32):
            x = x[None]
            c = np.asarray(sdk.run_aidge(modele, sdk.quantize_input(x))[0]).reshape(-1)
            cm = np.asarray(sdk.run_aidge(modele, sdk.quantize_input(np.ascontiguousarray(x[..., ::-1])))[0]).reshape(-1)
            extras.append(codes_avec_miroir(c, cm))
        np.savez(out / "codes_miroir.npz", test=np.array(sortie_codes["test"]), vrai=np.array(sortie_codes["vrai"]),
                 extras=np.array(extras), echelle=echelle, classes=np.array(classes))
    vela = resume_vela(out)
    ecarts = np.array(ecarts)
    resultat = {
        "run": args.run.name, "taille": taille, "target": args.target, "clipping": args.clipping,
        "calibration": len(arrays), "ensemble": args.split, "test_images": len(test),
        # Écart des logits int8 aux logits flottants : un biais par classe se corrige, un bruit par image non
        "ecart_logits": {"echelle_de_sortie": round(echelle, 5),
                         "biais_par_classe": dict(zip(classes, (round(float(v), 3) for v in ecarts.mean(0)))),
                         "ecart_type_par_classe": dict(zip(classes, (round(float(v), 3) for v in ecarts.std(0)))),
                         "quadratique": round(float(np.sqrt((ecarts ** 2).mean())), 3)},
        "flottant": resume(confusion["flottant"]), "int8": resume(confusion["int8"]),
        **({"int8_miroir": resume(confusion["int8_miroir"])} if args.flip else {}),
        "accord_flottant_int8": round(accord / len(test), 4),
        # Ne nommer l'espèce que si l'écart entre les deux premiers codes atteint un seuil : part d'images nommées
        # et part de noms justes (de quoi régler VOTE_MIN_MARGIN du firmware, sur une image seule)
        "seuil_inconnu": {str(seuil): {
            "nommees": round(sum(m >= seuil for m, _ in marges) / len(marges), 4),
            "justes": round(sum(j for m, j in marges if m >= seuil) / max(1, sum(m >= seuil for m, _ in marges)), 4)}
            for seuil in (0, 4, 8, 12, 16, 24, 32, 48)},
        **vela,
        "budgets": {"mram_kib": cfg["budgets"]["mram_kib"], "mram_ok": vela["mram_kib"] <= cfg["budgets"]["mram_kib"],
                    "sram_kib": cfg["budgets"]["sram_kib"], "sram_ok": vela["sram_kib"] <= cfg["budgets"]["sram_kib"]},
    }
    if (out / "verify.json").exists():
        resultat["verify"] = json.loads((out / "verify.json").read_text())
    fichier = "result.json" if args.split == "test" else f"result_{args.split}.json"
    (out / fichier).write_text(json.dumps(resultat, indent=1, ensure_ascii=False), encoding="utf-8")
    courts = ("flottant", "int8", "int8_miroir")   # sans la matrice de confusion à l'écran
    print(json.dumps({k: (v if k not in courts else {c: v[c] for c in ("top1", "moyenne_par_classe", "par_classe")})
                      for k, v in resultat.items() if k != "verify"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
