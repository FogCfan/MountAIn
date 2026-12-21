#!/usr/bin/env python3
# Exporte le détecteur par la chaîne du SDK du porteur, calibré sur de vraies images d'animaux, puis mesure ce
# que coûtent la résolution réduite et la quantification (cf. REQ-002, REQ-017, REQ-018, REQ-033).
#
# Entrées : l'ONNX aux sorties brutes (scripts/detector/export_onnx_npu.py) et les images entières d'un jeu de
# build_dataset_inat.py (dossier frames/). Chaque image porte la boîte trouvée par le même détecteur en flottant
# à 640 px sur l'image entière : c'est la référence. Le script compare à cette référence, sur des images qui
# n'ont pas servi à la calibration :
#   * le modèle flottant à la résolution de la carte : ce que coûte la résolution ;
#   * le graphe int8 : ce que coûte en plus la quantification.
# L'image vue par le modèle est celle de la carte : carré central, réduit à la taille d'entrée. Les sorties sont
# décodées par mountain.yolov10_decode, référence du décodeur du M55 ; celles du graphe int8 sont déquantifiées
# avec les échelles de model_io.json, comme le fera le firmware.
#
# Un animal est « retrouvé » si une détection de classe animal, de score >= --conf, recouvre la boîte de
# référence avec un IoU >= 0,5. Les images dont l'animal sort du carré central sont écartées.
#
# À lancer dans l'image docker/aidge/, dépôts du porteur en tête du PYTHONPATH (voir sdk_export_report.py) :
#   python scripts/npu/sdk_eval_detector.py --onnx models/detector/MDV6-yolov10-c_brut_320.onnx --size 320 \
#       --dataset data/datasets/inat/faune --verify
import argparse
import json
from pathlib import Path

import numpy as np

from sdk_commun import GrapheFlottant, aidge_core, ajuster_echelles, resserrer_sorties, resume_vela, sdk

from mountain import config, paths
from mountain.preprocess import board_view
from mountain.yolov10_decode import decode, iou

ANIMAL = 0
CANAUX_BOITES = 64                                              # 4 côtés x 16 cases de la DFL
CANAUX_CLASSES = len(config.detector()["model"]["classes"])


def vue_carte(chemin, boite, taille):
    """Carré central réduit à la taille d'entrée (tenseur NCHW dans [0, 1]), et la boîte de référence dans ce
    repère (None si l'animal en sort pour plus de la moitié de sa surface)."""
    vue, visible = board_view(chemin, taille, boite)
    return (vue.astype(np.float32) / 255.0).transpose(2, 0, 1)[None], visible


def sorties_nommees(tableaux, taille, echelles=None):
    """Sorties NCHW -> dictionnaire attendu par decode : box_p8, cls_p8… en NHWC, d'après la forme de chacune."""
    nommees = {}
    for i, t in enumerate(tableaux):
        t = np.asarray(t, dtype=np.float32)
        if t.shape[1] not in (CANAUX_BOITES, CANAUX_CLASSES):
            continue   # sonde de --taps
        if echelles is not None:
            t = t * echelles[i]
        genre = "box" if t.shape[1] == CANAUX_BOITES else "cls"
        nommees[f"{genre}_p{taille // t.shape[2]}"] = t[0].transpose(1, 2, 0)
    return nommees


def ajouter_sondes(onnx_path, sondes, destination, garde=True):
    """Copie de l'ONNX où les tenseurs ``sondes`` sont aussi des sorties, pour les relire sur la carte
    (scripts/board/probe_npu.py).

    Aidge ne garde pour sorties que les tenseurs que rien ne consomme : chaque sonde passe donc par un MaxPool
    de noyau 1, nommé « sonde<tenseur> », qui recopie les codes int8 sans les changer. Une sonde ne peut pas
    avoir la forme d'une sortie du détecteur : le firmware et le décodeur reconnaissent les sorties à leur forme.
    """
    import onnx
    from onnx import helper

    modele = onnx.shape_inference.infer_shapes(onnx.load(str(onnx_path)))
    connus = {v.name: v for v in modele.graph.value_info}
    for nom in sondes:
        if nom not in connus:
            raise SystemExit(f"--taps : pas de tenseur « {nom} » dans {onnx_path}")
        forme = [d.dim_value for d in connus[nom].type.tensor_type.shape.dim]
        if garde and forme[1] in (CANAUX_BOITES, CANAUX_CLASSES):
            raise SystemExit(f"--taps : « {nom} » a autant de canaux qu'une sortie du détecteur")
        sortie = f"sonde{nom}"
        modele.graph.node.append(helper.make_node("MaxPool", [nom], [sortie], name=sortie, kernel_shape=[1, 1],
                                                  strides=[1, 1]))
        modele.graph.output.append(helper.make_tensor_value_info(sortie, onnx.TensorProto.FLOAT, forme))
    onnx.checker.check_model(modele)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(modele, str(destination))
    return destination


def reference_des_sondes(out, io, image, taille, noms):
    """Écrit probe_reference.npz : les codes int8 (NHWC) que rend le modèle de référence TOSA sur ``image``
    (RGB888 brut, à la taille d'entrée) pour chaque sortie du modèle, sondes comprises, dans l'ordre de l'export."""
    import tosa_reference_model

    from mountain.chain import image_codes

    vue = np.frombuffer(Path(image).read_bytes(), dtype=np.uint8).reshape(taille, taille, 3)
    sorties, statut = tosa_reference_model.run((out / "model.tosa").read_bytes(),
                                               [np.ascontiguousarray(image_codes(vue, io))], verbosity="LOW")
    if statut.name != "TOSA_VALID":
        raise RuntimeError(f"modèle de référence TOSA : {statut.name}")
    np.savez_compressed(out / "probe_reference.npz", noms=np.array(noms), nombre=len(sorties),
                        **{f"sortie_{i}": np.asarray(s).astype(np.int8) for i, s in enumerate(sorties)})
    print(f"probe_reference.npz : {len(sorties)} sorties, {[tuple(np.asarray(s).shape[1:]) for s in sorties]}",
          flush=True)


def meilleure(detections, reference, conf):
    """(IoU, score) de la détection « animal » qui recouvre le mieux la boîte de référence."""
    animaux = [d for d in detections if int(d[5]) == ANIMAL and d[4] >= conf]
    return max(((iou(d[:4], reference), float(d[4])) for d in animaux), default=(0.0, 0.0))


def main():
    post = config.detector()["postprocess"]
    ap = argparse.ArgumentParser(description="Détecteur -> Ethos-U55 par le SDK, avec l'effet de la résolution et de l'int8")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--size", type=int, required=True, help="côté de l'entrée carrée")
    ap.add_argument("--dataset", type=Path, required=True, help="jeu de build_dataset_inat.py (journal.jsonl, frames/)")
    ap.add_argument("--calib", type=int, default=64, help="images de calibration")
    ap.add_argument("--eval", type=int, default=200, help="images d'évaluation, au plus")
    ap.add_argument("--eval-frames", type=Path,
                    help="évalue sur les images de ce fichier (frames_test.jsonl de fetch_test_frames.py) plutôt que "
                         "sur celles du jeu qui n'ont pas servi à la calibration")
    ap.add_argument("--calib-grands", type=int, default=0,
                    help="remplace ce nombre d'images de calibration par des grands plans (animal >= 60 %% du carré "
                         "central), pris à intervalles réguliers (annexe Qualité)")
    ap.add_argument("--scale-images", type=int, default=16,
                    help="images de calibration servant à ajuster les échelles de sortie")
    ap.add_argument("--conf", type=float, default=post["conf_threshold"])
    ap.add_argument("--clipping", default="MSE", choices=["MAX", "MSE", "AA", "KL"])
    ap.add_argument("--cls-range", type=float, default=0.0,
                    help="pleine échelle int8 des sorties de classe, en logits (0 : celle que calcule Aidge ; "
                         "voir sdk_commun.resserrer_sorties)")
    ap.add_argument("--silu-table", action="store_true",
                    help="exporte chaque SiLU en une seule table TOSA au lieu de TABLE, MUL et RESCALE "
                         "(scripts/npu/silu_table.py)")
    ap.add_argument("--rescale-maxpool", action="store_true",
                    help="ramène devant les max-pools le changement d'échelle qui les suit : Vela 5.1.0 ne "
                         "l'exécute pas sur le NPU (scripts/npu/rescale_maxpool.py)")
    ap.add_argument("--taps", nargs="+", default=[], metavar="TENSEUR",
                    help="tenseurs internes de l'ONNX ajoutés aux sorties, pour comparer couche par couche le NPU "
                         "au modèle de référence TOSA (scripts/board/probe_npu.py)")
    ap.add_argument("--taps-sans-garde", action="store_true",
                    help="permet une sonde de 64 ou 3 canaux (têtes de la branche classes) pour un diagnostic sur PC "
                         "avec scripts/detector/diag_sondes_psa.py ; le rapport d'évaluation de l'export est alors "
                         "faussé (la sonde est prise pour une sortie du détecteur) : ne pas flasher cet export")
    ap.add_argument("--probe-image", type=Path,
                    help="image RGB888 brute à la taille d'entrée (selftest_<taille>.rgb de sdk_eval_chain.py) : "
                         "écrit dans probe_reference.npz toutes les sorties du modèle de référence TOSA")
    ap.add_argument("--target", choices=sorted(sdk.TARGETS), default="hp")
    ap.add_argument("--out", type=Path, help="défaut : exports/npu/sdk_<modèle>_<cible>_eval")
    ap.add_argument("--verify", action="store_true", help="compare le TOSA au graphe Aidge (modèle de référence TOSA)")
    ap.add_argument("--dump-cases", type=int, default=0,
                    help="écrit dans cases.npz les sorties int8 de ce nombre d'images d'évaluation, pour "
                         "tests/check_yolov10_decode_cpp.py")
    args = ap.parse_args()
    aidge_core.Log.set_console_level(aidge_core.Level.Error)
    out = args.out or paths.EXPORT_NPU / f"sdk_{args.onnx.stem}_{args.target}_eval"
    source = args.onnx
    if args.taps:
        args.onnx = ajouter_sondes(source, args.taps, out / "sondes.onnx", garde=not args.taps_sans_garde)

    journal = [json.loads(l) for l in (args.dataset / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    images = sorted((e for e in journal if e.get("image_entiere")), key=lambda e: e["image_entiere"])
    # Une image sur k pour la calibration, prises à intervalles réguliers : toutes les espèces y sont
    pas = max(2, len(images) // args.calib)
    calibration = images[::pas][:args.calib]
    if args.calib_grands:
        from PIL import Image as _Image

        def _fraction(e):
            b, (w, h) = e["boite_entiere"], _Image.open(args.dataset / e["image_entiere"]).size
            return max(b[2] - b[0], b[3] - b[1]) / min(w, h)

        grands = [e for e in images if e not in calibration and _fraction(e) >= 0.6]
        k = min(args.calib_grands, len(grands))
        grands = [grands[i * len(grands) // k] for i in range(k)]
        calibration = calibration[:args.calib - k] + grands
    if args.eval_frames:
        evaluation = [json.loads(l) for l in args.eval_frames.read_text(encoding="utf-8").splitlines()]
    else:
        evaluation = [e for e in images if e not in calibration]
    if len(evaluation) > args.eval:
        evaluation = [evaluation[i * len(evaluation) // args.eval] for i in range(args.eval)]
    arrays = [vue_carte(args.dataset / e["image_entiere"], e["boite_entiere"], args.size)[0] for e in calibration]
    print(f"{len(arrays)} images de calibration, {len(evaluation)} d'évaluation, écrêtage {args.clipping}", flush=True)

    # Plancher des logits de classe, noté dans l'ONNX par mountain.yolov10.export_onnx (0 : aucun)
    import onnx

    proprietes = {p.key: p.value for p in onnx.load(str(source), load_external_data=False).metadata_props}
    plancher = float(proprietes.get("cls_logit_floor", 0.0))

    dims = [1, 3, args.size, args.size]
    flottant = GrapheFlottant(args.onnx, dims)
    flottant.installer()
    # Constantes du décodeur, que le firmware lit dans model_io.hpp (model::params) : cf. REQ-010 à REQ-012
    params = {"classes": list(config.detector()["model"]["classes"]), "strides": list(post["strides"]),
              "dfl_bins": post["dfl_bins"], "conf_threshold": float(args.conf),
              "nms_iou": float(post["iou_threshold"]), "cls_logit_floor": plancher}
    facteurs = {}
    if args.cls_range:
        # Entre la quantification et l'export du SDK : resserrer l'échelle des sorties de classe
        # (cf. REQ-017, REQ-018)
        quantifier = sdk.quantize

        def quantifier_puis_resserrer(model, *a, **k):
            nb = quantifier(model, *a, **k)
            classes = [i for i, (noeud, j) in enumerate(model.get_ordered_outputs())
                       if noeud.get_operator().get_output(j).dims[1] == len(params["classes"])]
            facteurs.update(resserrer_sorties(model, flottant, arrays[:args.scale_images], classes, args.cls_range))
            return nb

        sdk.quantize = quantifier_puis_resserrer
    silu = {}
    if args.silu_table:
        # Mêmes codes pour le modèle de référence TOSA, une table au lieu de quatre opérateurs pour le NPU
        import silu_table

        silu = silu_table.installer()
    rescale = {}
    if args.rescale_maxpool:
        import rescale_maxpool

        rescale = rescale_maxpool.installer()
    modele, _, _, io = sdk.export_model(args.onnx, out, dims, arrays, nb_samples=len(arrays), clipping=args.clipping,
                                        verify_tosa=args.verify, target=args.target, params=params)

    # Échelles de sortie. Le SDK les ajuste sur une seule image : une sortie de classe peut y être presque partout
    # au plancher (ou entièrement nulle), et l'échelle ajustée ne vaut alors rien — mesuré le 2026-12-08, échelle
    # 0 sur cls_p32 et rappel int8 de 40 %. Elles sont donc réajustées ici par moindres carrés sur plusieurs images
    # de calibration, et model_io.json est réécrit avec ces valeurs.
    echelles, _ = ajuster_echelles(flottant, modele, arrays[:args.scale_images])
    echelles_sdk = [s["dequantize_scale"] for s in io["outputs"]]
    for sortie, echelle in zip(io["outputs"], echelles):
        sortie["dequantize_scale"] = echelle
    sdk.write_model_io(out, io)
    if args.probe_image:
        reference_des_sondes(out, io, args.probe_image, args.size, [str(n.name()) for n, _ in
                                                                    modele.get_ordered_outputs()])

    lignes, code_max, cas = [], {}, {}
    a_garder = set(range(0, len(evaluation), max(1, len(evaluation) // args.dump_cases))) if args.dump_cases else set()
    for i, e in enumerate(evaluation):
        x, reference = vue_carte(args.dataset / e["image_entiere"], e["boite_entiere"], args.size)
        if reference is None:
            continue
        f = decode(sorties_nommees(flottant(x), args.size), conf=args.conf, cls_floor=plancher)
        codes = sdk.run_aidge(modele, sdk.quantize_input(x))
        for nom, t in sorties_nommees(codes, args.size).items():
            code_max[nom] = max(code_max.get(nom, -128), int(t.max()))
            if i in a_garder and len(cas.get(nom, ())) < args.dump_cases:
                cas.setdefault(nom, []).append(np.round(t).astype(np.int8))
        q = decode(sorties_nommees(codes, args.size, echelles), conf=args.conf, cls_floor=plancher)
        (iou_f, score_f), (iou_q, score_q) = meilleure(f, reference, args.conf), meilleure(q, reference, args.conf)
        lignes.append({"image": e["image_entiere"], "espece": e["espece"],
                       "cote_px": round(min(reference[2] - reference[0], reference[3] - reference[1]), 1),
                       "iou_flottant": round(iou_f, 3), "score_flottant": round(score_f, 3),
                       "iou_int8": round(iou_q, 3), "score_int8": round(score_q, 3),
                       "detections_flottant": len(f), "detections_int8": len(q)})
        if (i + 1) % 50 == 0:
            print(f"  évaluation : {i + 1}/{len(evaluation)}", flush=True)

    def rappel(cle, sous_ensemble):
        return round(sum(l[cle] >= 0.5 for l in sous_ensemble) / len(sous_ensemble), 4) if sous_ensemble else None

    petit = post["min_box_px"]
    tranches = {"toutes": lignes, f"cote < {2 * petit} px": [l for l in lignes if l["cote_px"] < 2 * petit],
                f"cote >= {2 * petit} px": [l for l in lignes if l["cote_px"] >= 2 * petit]}
    resultat = {
        "onnx": str(args.onnx), "taille": args.size, "target": args.target, "clipping": args.clipping,
        "conf": args.conf, "plancher_logits_classe": plancher, "plage_sorties_classe": args.cls_range,
        "facteurs_sorties_classe": {str(i): round(f, 3) for i, f in facteurs.items()},
        "silu_en_table": silu.get("silu", 0), "rescale_devant_maxpool": rescale.get("rescale", 0),
        "sondes": list(args.taps),
        "calibration": len(arrays), "evaluation": len(lignes),
        "ecartees_hors_champ": len(evaluation) - len(lignes),
        "rappel": {nom: {"images": len(t), "flottant": rappel("iou_flottant", t), "int8": rappel("iou_int8", t)}
                   for nom, t in tranches.items()},
        "iou_moyen": {"flottant": round(float(np.mean([l["iou_flottant"] for l in lignes])), 4),
                      "int8": round(float(np.mean([l["iou_int8"] for l in lignes])), 4)},
        "score_moyen_des_retrouves": {
            "flottant": round(float(np.mean([l["score_flottant"] for l in lignes if l["iou_flottant"] >= 0.5] or [0])), 4),
            "int8": round(float(np.mean([l["score_int8"] for l in lignes if l["iou_int8"] >= 0.5] or [0])), 4)},
        "echelles_de_sortie": [round(s, 5) for s in echelles],
        "echelles_du_sdk_sur_une_image": [round(s, 5) for s in echelles_sdk],
        "code_int8_maximal": dict(sorted(code_max.items())), **resume_vela(out),
    }
    if (out / "verify.json").exists():
        resultat["verify"] = json.loads((out / "verify.json").read_text())
    (out / "result.json").write_text(json.dumps(resultat, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "evaluation.json").write_text(json.dumps(lignes, indent=1, ensure_ascii=False), encoding="utf-8")
    if cas:
        # Sorties int8 (NHWC) de quelques images et de quoi les décoder : cas réels pour le décodeur C++
        noms = sorted(cas)
        principales = [i for i, t in enumerate(codes) if np.asarray(t).shape[1] in (CANAUX_BOITES, CANAUX_CLASSES)]
        echelle_de = {nom: echelles[i] for i, nom in zip(principales, sorties_nommees(codes, args.size))}
        np.savez_compressed(out / "cases.npz", noms=np.array(noms), taille=args.size, plancher=plancher,
                            conf=args.conf, echelles=np.array([echelle_de[nom] for nom in noms]),
                            **{f"codes_{nom}": np.stack(cas[nom]) for nom in noms})
    print(json.dumps({k: v for k, v in resultat.items() if k != "verify"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
