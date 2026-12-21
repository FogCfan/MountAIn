"""Rejet des inconnus du classifieur alpes10 : trois scores sur les sorties int8, AUROC, seuil en codes int8.

Modèle : l'export int8 KL 40 (calibration iNat, ``calibration.per_class`` 40, graine ``calibration.seed``), comme
``scripts/classifier/eval_nuit_jour.py`` et ``scripts/npu/sdk_export_classifier.py``.

Connus : test iNat des 10 classes (``ensemble == test``). Inconnus : ``data/datasets/camera_traps/inconnus``
(``scripts/classifier/jeu_inconnus.py``).

Scores (plus grand = plus sûr que l'imagette est une espèce connue) :
* ``prob_max`` : probabilité max, softmax des codes int8 multipliés par l'échelle de sortie ;
* ``marge`` : écart en codes int8 entre les deux premières classes ;
* les deux après vote miroir (``mountain.chain.codes_avec_miroir``, comme ``-DPIPELINE_FLIP=ON``) : les codes de
  l'imagette et de son miroir gauche-droite sont moyennés, (a + b) >> 1.

Seuil : le plus grand seuil qui garde le top-1 des connus à au plus 2 points sous le top-1 sans rejet (un connu
rejeté compte comme une erreur). Le taux de rejet des inconnus est donné à ce seuil.

Les codes sont mis en cache (``artifacts/rejet_inconnus/codes-<nom>.npz``) : une relecture ne refait pas l'export.

Reproduire : ``.venv/Scripts/python.exe scripts/classifier/rejet_inconnus.py --run alpes10_mobilenetv2_050_128_ema_mix_kd_terrain03_g0 --nom terrain03``
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "scripts" / "npu"))   # sdk_commun, comme sdk_export_classifier.py
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sdk_commun import GrapheFlottant, aidge_core, resume_vela, sdk  # noqa: E402

from mountain import paths  # noqa: E402
from mountain.chain import codes_avec_miroir  # noqa: E402
from mountain.preprocess import classifier_crop_input  # noqa: E402
from jeu_inconnus import SORTIE as DOSSIER_INCONNUS  # noqa: E402

PERTE_MAX = 0.02   # top-1 des connus : perte tolérée par le rejet (points / 100)


def lire_csv(chemin: Path):
    with open(chemin, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def boite(l):
    return tuple(float(l[k]) for k in ("x1", "y1", "x2", "y2"))


def elements_du_jeu(cfg, classes):
    """(connus, inconnus) : listes de (chemin, boîte, indice de classe) et (chemin, boîte, condition)."""
    dossier_inat = paths.INAT_DATASETS / cfg["dataset"]["name"]
    test = sorted((l for l in lire_csv(dossier_inat / "sources.csv")
                   if l["ensemble"] == "test" and l["espece"] in classes), key=lambda l: l["fichier"])
    connus = [(dossier_inat / l["fichier"], boite(l), classes.index(l["espece"])) for l in test]
    inconnus_csv = lire_csv(DOSSIER_INCONNUS / "sources.csv")
    inconnus = [(paths.DATASETS / "camera_traps" / l["fichier"], boite(l), l["condition"]) for l in inconnus_csv]
    return connus, inconnus


def codes_du_modele(cfg, run, classes, nom, calib_par_espece, clipping, taille, marge):
    """Export int8 (même calibration que sdk_export_classifier.py) -> (fonction de codes, échelle de sortie)."""
    dossier_inat = paths.INAT_DATASETS / cfg["dataset"]["name"]
    lignes = [l for l in lire_csv(dossier_inat / "sources.csv") if l["espece"] in classes]
    tirage = random.Random(cfg["calibration"]["seed"])
    calibration = []
    for classe in classes:
        choix = sorted((l for l in lignes if l["ensemble"] == "train" and l["espece"] == classe), key=lambda l: l["fichier"])
        calibration += tirage.sample(choix, min(calib_par_espece, len(choix)))
    tirage.shuffle(calibration)
    arrays = [classifier_crop_input(dossier_inat / l["fichier"], boite(l), taille, marge) for l in calibration]
    print(f"export : {len(arrays)} images de calibration, écrêtage {clipping}", flush=True)

    onnx_path = run / "model.onnx"
    flottant = GrapheFlottant(onnx_path, [1, 3, taille, taille])
    flottant.installer()
    out = paths.EXPORT_NPU / f"exp-classifieur-2026-12-16-rejet-{nom}-{clipping.lower()}{calib_par_espece}"
    modele, _, _, io = sdk.export_model(
        onnx_path, out, [1, 3, taille, taille], arrays, nb_samples=len(arrays), clipping=clipping,
        verify_tosa=False, target="he", model_name=run.name,
        params={"classes": classes, "top_k": min(3, len(classes)), "crop_margin": marge})
    return modele, float(io["outputs"][0]["dequantize_scale"]), out


def codes_par_image(modele, elements, tenseur):
    """Codes int8 de chaque imagette et de son miroir gauche-droite (le firmware classe l'imagette retournée)."""
    n = len(elements)
    sortie = {"brut": None, "miroir": None}
    for cle in sortie:
        sortie[cle] = np.zeros((n, 10), dtype=np.int64)
    for i, (chemin, bte, _) in enumerate(elements):
        x = tenseur(chemin, bte)
        xm = np.ascontiguousarray(x[..., ::-1])   # axe de la largeur, comme chain.py : imagette[:, ::-1]
        sortie["brut"][i] = np.asarray(sdk.run_aidge(modele, sdk.quantize_input(x))[0]).reshape(-1)
        sortie["miroir"][i] = np.asarray(sdk.run_aidge(modele, sdk.quantize_input(xm))[0]).reshape(-1)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n}", flush=True)
    return sortie


def scores(codes, echelle):
    """codes (N, K) int -> (prédiction, probabilité max, marge en codes)."""
    logits = codes.astype(np.float64) * echelle
    logits -= logits.max(axis=1, keepdims=True)
    proba = np.exp(logits)
    proba /= proba.sum(axis=1, keepdims=True)
    tri = np.sort(codes, axis=1)
    return codes.argmax(axis=1), proba.max(axis=1), (tri[:, -1] - tri[:, -2]).astype(np.float64)


def auroc(s_connus, s_inconnus):
    """Probabilité qu'un connu ait un score plus grand qu'un inconnu (égalités comptées pour moitié)."""
    diff = s_connus[:, None] - s_inconnus[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def seuil_recommande(s_connus, juste_connus, s_inconnus, jour):
    """Plus grand seuil t (on accepte si score >= t) qui garde le top-1 des connus à PERTE_MAX près."""
    base = float(juste_connus.mean())
    meilleur = float(s_connus.min())   # repli : tout accepter
    for t in np.unique(s_connus):   # le top-1 accepté décroît avec t : on garde le plus grand t admis
        accepte = float((juste_connus & (s_connus >= t)).mean())
        if accepte >= base - PERTE_MAX:
            meilleur = float(t)
    return {"seuil": round(meilleur, 4),
            "rejet_inconnus": round(float((s_inconnus < meilleur).mean()), 4),
            "rejet_inconnus_jour": round(float((s_inconnus[jour] < meilleur).mean()), 4),
            "rejet_connus": round(float((s_connus < meilleur).mean()), 4),
            "top1_connus_retenu": round(float((juste_connus & (s_connus >= meilleur)).mean()), 4),
            "top1_connus_sans_rejet": round(base, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="nom du dossier sous models/classifier_mobilenetv2/")
    ap.add_argument("--nom", required=True, help="étiquette courte (ex. terrain03)")
    ap.add_argument("--clipping", default="KL", choices=["MAX", "MSE", "AA", "KL"])
    ap.add_argument("--calib-per-class", type=int, default=40)
    ap.add_argument("--config", type=Path, default=paths.CLASSIFIER_MBV2_CONFIG)
    ap.add_argument("--recalculer", action="store_true", help="ignore le cache de codes")
    args = ap.parse_args()
    aidge_core.Log.set_console_level(aidge_core.Level.Error)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run = paths.CLASSIFIER_MBV2_DIR / args.run
    classes = json.loads((run / "classes.json").read_text(encoding="utf-8"))
    taille = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["taille"]
    marge = float(cfg["crop_margin"])
    dossier_cache = RACINE / "artifacts" / "rejet_inconnus"
    cache = dossier_cache / f"codes-{args.nom}-{args.clipping.lower()}{args.calib_per_class}.npz"

    connus, inconnus = elements_du_jeu(cfg, classes)
    print(f"connus : {len(connus)} imagettes (test 10 classes), inconnus : {len(inconnus)}", flush=True)

    if cache.exists() and not args.recalculer:
        d = np.load(cache, allow_pickle=False)
        echelle = float(d["echelle"])
        c_brut, c_miroir = d["connus_brut"], d["connus_miroir"]
        i_brut, i_miroir = d["inconnus_brut"], d["inconnus_miroir"]
        print(f"codes relus depuis {cache.name}", flush=True)
    else:
        def tenseur(chemin, bte):
            return classifier_crop_input(chemin, bte, taille, marge)
        modele, echelle, _ = codes_du_modele(cfg, run, classes, args.nom, args.calib_per_class, args.clipping,
                                             taille, marge)
        c = codes_par_image(modele, [(p, b, k) for p, b, k in connus], tenseur)
        i = codes_par_image(modele, [(p, b, k) for p, b, k in inconnus], tenseur)
        c_brut, c_miroir, i_brut, i_miroir = c["brut"], c["miroir"], i["brut"], i["miroir"]
        dossier_cache.mkdir(parents=True, exist_ok=True)
        np.savez(cache, echelle=echelle, connus_brut=c_brut, connus_miroir=c_miroir,
                 inconnus_brut=i_brut, inconnus_miroir=i_miroir)
        print(f"codes écrits : {cache}", flush=True)

    labels = np.array([k for _, _, k in connus])
    condition = np.array([k for _, _, k in inconnus])
    jour = condition == "jour"

    # Connus : codes de l'imagette seule, puis moyennés avec le miroir comme le firmware (-DPIPELINE_FLIP=ON).
    c_miroir_moy = np.stack([codes_avec_miroir(a, b) for a, b in zip(c_brut, c_miroir)]).astype(np.int64)
    i_miroir_moy = np.stack([codes_avec_miroir(a, b) for a, b in zip(i_brut, i_miroir)]).astype(np.int64)
    jeux = {"brut": (c_brut, i_brut), "miroir": (c_miroir_moy, i_miroir_moy)}

    resultats = {}
    for nom_vote, (cc, ci) in jeux.items():
        pred_c, pmax_c, marge_c = scores(cc, echelle)
        pred_i, pmax_i, marge_i = scores(ci, echelle)
        juste = pred_c == labels
        for nom_score, sc, si in (("prob_max", pmax_c, pmax_i), ("marge", marge_c, marge_i)):
            cle = f"{nom_score}_{nom_vote}"
            seuil = seuil_recommande(sc, juste, si, jour)
            resultats[cle] = {
                "auroc_tous": round(auroc(sc, si), 4),
                "auroc_jour": round(auroc(sc, si[jour]), 4),
                **seuil,
            }
            if nom_score == "marge":
                resultats[cle]["seuil_codes"] = int(seuil["seuil"])
    top1_brut = float((scores(c_brut, echelle)[0] == labels).mean())
    top1_miroir = float((scores(c_miroir_moy, echelle)[0] == labels).mean())

    print(f"\nconnus : {len(connus)}, top-1 int8 sans rejet : brut {top1_brut:.4f}, miroir {top1_miroir:.4f}")
    print(f"inconnus : {len(inconnus)} dont {int(jour.sum())} de jour ; seuil : top-1 connus perdant <= {PERTE_MAX:.2f}")
    print(f"{'score':<20}{'AUROC tous':>11}{'AUROC jour':>11}{'seuil':>9}{'rejet inc.':>11}{'rejet jour':>11}"
          f"{'rejet conn.':>12}{'top-1 retenu':>13}")
    for cle, r in resultats.items():
        print(f"{cle:<20}{r['auroc_tous']:>11.4f}{r['auroc_jour']:>11.4f}{r['seuil']:>9}"
              f"{r['rejet_inconnus']:>11.4f}{r['rejet_inconnus_jour']:>11.4f}{r['rejet_connus']:>12.4f}"
              f"{r['top1_connus_retenu']:>13.4f}")

    sortie = RACINE / "artifacts" / "rejet_inconnus" / f"{args.nom}-{args.clipping.lower()}{args.calib_per_class}.json"
    sortie.write_text(json.dumps({"run": run.name, "echelle_sortie": round(echelle, 6), "connus": len(connus),
                                  "inconnus": len(inconnus), "inconnus_jour": int(jour.sum()),
                                  "top1_sans_rejet": {"brut": top1_brut, "miroir": top1_miroir},
                                  "scores": resultats}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"résultats : {sortie}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
