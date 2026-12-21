"""Top-1 int8 d'un classifieur alpes10 sur le sous-jeu nuit / IR et le sous-jeu jour (Missouri), et sur le test iNat.

Le modèle est exporté ici comme ``scripts/npu/sdk_export_classifier.py`` le fait (même calibration : images
d'entraînement iNat, ``calibration.per_class`` par espèce, graine de ``calibration.seed``), puis mesuré sur :

* ``nuit`` et ``jour`` : sous-jeux Missouri de ``scripts/classifier/sous_jeu_nuit_jour.py`` (data/datasets/camera_traps/alpes_nuit_jour) ;
* ``jour_inat`` : test iNat des 6 espèces que Missouri couvre (référence de jour, effectif plus grand).

Deux arg max sont donnés pour chaque sous-jeu :
* ``10 classes`` : argmax sur les 10 sorties d'alpes10 ;
* ``6 classes Missouri`` : argmax restreint aux 6 espèces que la source peut contenir (liste fixée à l'avance par la
  correspondance d'espèces, sans utiliser les étiquettes du sous-jeu).

Les effectifs par espèce sont donnés ; une espèce de moins de 30 imagettes rend sa mesure fragile.

Reproduire : ``.venv/Scripts/python.exe scripts/classifier/eval_nuit_jour.py --run alpes10_mobilenetv2_050_128_ema_mix_kd_g0 --nom g0``
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "scripts" / "npu"))   # sdk_commun, comme sdk_export_classifier.py
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sdk_commun import GrapheFlottant, aidge_core, resume_vela, sdk  # noqa: E402

from mountain import paths  # noqa: E402
from mountain.preprocess import classifier_crop_input  # noqa: E402
from sous_jeu_nuit_jour import CORRESPONDANCE, SORTIE as SOUS_JEU  # noqa: E402

SEUIL_FRAGILE = 30
ESPECES_MISSOURI = sorted(set(CORRESPONDANCE.values()))


def lire_sous_jeu(dossier: Path):
    with open(dossier / "sources.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ensembles(cfg, classes):
    """Sous-jeux à mesurer : (nom, [(chemin, boîte, espèce)])."""
    dossier_inat = paths.INAT_DATASETS / cfg["dataset"]["name"]
    with open(dossier_inat / "sources.csv", encoding="utf-8") as f:
        inat = [l for l in csv.DictReader(f) if l["ensemble"] == "test" and l["espece"] in ESPECES_MISSOURI]
    sous = lire_sous_jeu(SOUS_JEU)
    out = {}
    for condition in ("jour", "nuit"):
        lignes = sorted((l for l in sous if l["condition"] == condition), key=lambda l: (l["fichier"], l["x1"]))
        out[condition] = [(paths.DATASETS / "camera_traps" / l["fichier"],
                           tuple(float(l[k]) for k in ("x1", "y1", "x2", "y2")), l["espece"]) for l in lignes]
    out["jour_inat"] = [(dossier_inat / l["fichier"], tuple(float(l[k]) for k in ("x1", "y1", "x2", "y2")), l["espece"])
                        for l in sorted(inat, key=lambda l: l["fichier"])]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="nom du dossier sous models/classifier_mobilenetv2/")
    ap.add_argument("--nom", required=True, help="étiquette courte pour les sorties (ex. g0, terrain03)")
    ap.add_argument("--clipping", default="KL", choices=["MAX", "MSE", "AA", "KL"])
    ap.add_argument("--calib-per-class", type=int, default=40)
    ap.add_argument("--config", type=Path, default=paths.CLASSIFIER_MBV2_CONFIG)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    aidge_core.Log.set_console_level(aidge_core.Level.Error)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run = paths.CLASSIFIER_MBV2_DIR / args.run
    classes = json.loads((run / "classes.json").read_text(encoding="utf-8"))
    taille = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["taille"]
    marge = float(cfg["crop_margin"])
    onnx_path = run / "model.onnx"
    dossier_inat = paths.INAT_DATASETS / cfg["dataset"]["name"]
    out = paths.EXPORT_NPU / f"exp-classifieur-2026-12-16-nuit-{args.nom}-{args.clipping.lower()}{args.calib_per_class}"

    def tenseur(chemin, boite):
        return classifier_crop_input(chemin, boite, taille, marge)

    # Calibration : mêmes images que sdk_export_classifier.py (train iNat, tirage graine calibration.seed)
    with open(dossier_inat / "sources.csv", encoding="utf-8") as f:
        lignes = [l for l in csv.DictReader(f) if l["espece"] in classes]
    tirage = random.Random(cfg["calibration"]["seed"])
    calibration = []
    for classe in classes:
        choix = sorted((l for l in lignes if l["ensemble"] == "train" and l["espece"] == classe), key=lambda l: l["fichier"])
        calibration += tirage.sample(choix, min(args.calib_per_class, len(choix)))
    tirage.shuffle(calibration)
    arrays = [tenseur(dossier_inat / l["fichier"], tuple(float(l[k]) for k in ("x1", "y1", "x2", "y2")))
              for l in calibration]
    print(f"export : {len(arrays)} images de calibration, écrêtage {args.clipping}", flush=True)

    flottant = GrapheFlottant(onnx_path, [1, 3, taille, taille])
    flottant.installer()
    modele, _, _, io = sdk.export_model(
        onnx_path, out, [1, 3, taille, taille], arrays, nb_samples=len(arrays), clipping=args.clipping,
        verify_tosa=False, target="he", model_name=run.name,
        params={"classes": classes, "top_k": min(3, len(classes)), "crop_margin": marge})
    echelle = io["outputs"][0]["dequantize_scale"]

    ens = ensembles(cfg, classes)
    resultats = {}
    for nom, elements in ens.items():
        n = len(classes)
        masque6 = np.array([c in ESPECES_MISSOURI for c in classes])
        conf = {k: np.zeros((n, n), dtype=np.int64) for k in ("int8", "flottant")}
        ok10 = ok6 = okf = 0
        par_espece = Counter()
        for i, (chemin, boite, espece) in enumerate(elements):
            x = tenseur(chemin, boite)
            logits = np.asarray(flottant(x)[0]).reshape(-1)
            codes = np.asarray(sdk.run_aidge(modele, sdk.quantize_input(x))[0]).reshape(-1).astype(np.int64)
            vrai = classes.index(espece)
            q10 = int(codes.argmax())
            q6 = int(np.where(masque6, codes, codes.min() - 1).argmax())
            conf["int8"][vrai, q10] += 1
            conf["flottant"][vrai, int(logits.argmax())] += 1
            ok10 += q10 == vrai
            ok6 += q6 == vrai
            okf += int(logits.argmax()) == vrai
            par_espece[espece] += 1
            if (i + 1) % 100 == 0:
                print(f"  {nom} : {i + 1}/{len(elements)}", flush=True)
        total = len(elements)
        resultats[nom] = {
            "imagettes": total,
            "top1_int8_10_classes": round(ok10 / total, 4) if total else None,
            "top1_int8_6_classes_missouri": round(ok6 / total, 4) if total else None,
            "top1_flottant_10_classes": round(okf / total, 4) if total else None,
            "effectif_par_espece": dict(sorted(par_espece.items())),
            "especes_fragiles": sorted(e for e, v in par_espece.items() if v < SEUIL_FRAGILE),
            "confusion_int8": conf["int8"].tolist(),
        }
        print(f"{nom} : {total} imagettes, int8 10 cl. {ok10 / max(total, 1):.4f}, "
              f"int8 6 cl. {ok6 / max(total, 1):.4f}, flottant {okf / max(total, 1):.4f}", flush=True)

    resultat = {"run": run.name, "nom": args.nom, "clipping": args.clipping, "calib_par_espece": args.calib_per_class,
                "calibration": len(arrays), "taille": taille, "classes": classes, "echelle_sortie": round(echelle, 5),
                "export": str(out.relative_to(RACINE)) if out.is_relative_to(RACINE) else str(out),
                "ensembles": resultats, "vela": resume_vela(out)}
    sortie = args.out_json or (RACINE / "artifacts" / "nuit_jour" / f"{args.nom}-{args.clipping.lower()}{args.calib_per_class}.json")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"résultats : {sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
