"""Référence Python de la chaîne de la carte : détecteur -> décodage -> recadrage -> classifieur
(cf. REQ-007 à REQ-015).

Suit pas à pas ``cpp/pipeline_runner/main.cpp`` : codes int8 de l'image, sorties du détecteur déquantifiées avec
les échelles de ``model_io.json``, décodage (``mountain.yolov10_decode``), puis, pour chaque détection « animal »,
recadrage (``mountain.crop``) et classification. Les deux modèles sont des fonctions passées par l'appelant, qui
prennent et rendent des codes int8 : le modèle de référence TOSA de l'export, ou les sorties relues sur la carte.
Module en NumPy seul, importable dans l'image Aidge.
"""

from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np

from .crop import crop
from .yolov10_decode import REG_MAX, STRIDES, decode, iou

#: Candidats gardés avant la fusion des boîtes : kMaxCandidates du firmware.
MAX_CANDIDATES = 64
#: Détections retenues par image (REQ-012) : DETECTION_MAX_DET du firmware.
MAX_DETECTIONS = 5
#: Classe du détecteur dont les boîtes passent au classifieur.
ANIMAL = "animal"
#: IoU avec la boîte de référence à partir duquel un animal compte comme retrouvé.
IOU_RETROUVE = 0.5
#: Tranches du bilan des boîtes annotées à la main, par plus petit côté dans l'image vue par la carte (px) ;
#: 24 px est la taille minimale visée (REQ-033).
TRANCHES_BOITES = (("toutes", 0, float("inf")), ("cote < 24 px", 0, 24), ("24 <= cote < 48 px", 24, 48),
                   ("48 <= cote < 96 px", 48, 96), ("cote >= 96 px", 96, float("inf")))
#: Tranches du bilan, par plus grand côté de l'animal dans l'image vue par la carte (px).
TRANCHES = (("toutes", 0, float("inf")), ("cote < 96 px", 0, 96), ("96 <= cote < 192 px", 96, 192),
            ("cote >= 192 px", 192, float("inf")))


def image_codes(image: np.ndarray, io: dict) -> np.ndarray:
    """Image ``[H, W, 3]`` uint8 -> codes int8 ``[1, H, W, 3]`` (NHWC), comme la table ``image::QuantLut`` du SDK."""
    entree = io["input"]
    codes = np.floor(image.astype(np.float32) * np.float32(entree["pixel_to_code_scale"]) + np.float32(0.5))
    return np.clip(codes + int(entree.get("zero_point", 0)), -128, 127).astype(np.int8)[None]


def detector_outputs(codes: list, io: dict, size: int) -> dict:
    """Sorties int8 du détecteur (NHWC, dans l'ordre de ``model_io.json``) -> dictionnaire attendu par ``decode``.

    Déquantification du firmware : ``(code - zéro) × échelle`` en simple précision. Chaque sortie est nommée
    d'après sa forme : 64 canaux pour les boîtes, sinon les classes ; le pas vient de la taille de la grille.
    """
    nommees = {}
    for sortie, tableau in zip(io["outputs"], codes):
        tableau = np.asarray(tableau)
        tableau = tableau.reshape(tableau.shape[-3:])   # sans la dimension de lot
        genre = "box" if tableau.shape[-1] == 4 * REG_MAX else "cls"
        nommees[f"{genre}_p{size // tableau.shape[0]}"] = (
            (tableau.astype(np.float32) - np.float32(sortie.get("zero_point", 0))) * np.float32(sortie["dequantize_scale"]))
    return nommees


def best_species(codes: np.ndarray, scale: float) -> tuple[int, float]:
    """Espèce la plus probable (la première en cas d'égalité) et sa probabilité : softmax des logits."""
    codes = np.asarray(codes).reshape(-1).astype(np.int32)
    meilleure = int(codes.argmax())
    ecarts = (codes - codes[meilleure]).astype(np.float32) * np.float32(scale)
    return meilleure, float(np.float32(1.0) / np.exp(ecarts, dtype=np.float32).sum(dtype=np.float32))


def codes_avec_miroir(codes: np.ndarray, codes_miroir: np.ndarray) -> np.ndarray:
    """Codes de l'imagette et de son miroir gauche-droite -> leur demi-somme arrondie vers le bas, en int8.

    C'est ce que fait le firmware compilé avec ``-DPIPELINE_FLIP=ON`` : (a + b) >> 1, décalage arithmétique. La
    demi-somme reste dans la plage d'un int8, donc dans la place prévue pour les codes du classifieur.
    """
    somme = np.asarray(codes).reshape(-1).astype(np.int16) + np.asarray(codes_miroir).reshape(-1).astype(np.int16)
    return (somme >> 1).astype(np.int8)


def fnv1a(octets: bytes) -> int:
    """Empreinte FNV-1a sur 32 bits, celle que le firmware calcule sur chaque imagette."""
    empreinte = 2166136261
    for octet in octets:
        empreinte = ((empreinte ^ octet) * 16777619) & 0xFFFFFFFF
    return empreinte


def decode_detections(codes: list, io: dict, size: int, max_det: int = MAX_DETECTIONS) -> np.ndarray:
    """Sorties int8 du détecteur -> détections ``[x1, y1, x2, y2, score, classe]``, réglages lus dans l'export."""
    params = io["params"]
    if tuple(params["strides"]) != STRIDES or params["dfl_bins"] != REG_MAX:
        raise ValueError(f"export décodé avec d'autres pas ou intervalles DFL : {params}")
    return decode(detector_outputs(codes, io, size), conf=params["conf_threshold"], max_det=max_det,
                  cls_floor=params["cls_logit_floor"], nms_iou=params["nms_iou"], max_candidates=MAX_CANDIDATES)


def classify_detections(image: np.ndarray, detections: np.ndarray, classifier: Callable, det_io: dict, cls_io: dict,
                        empreintes: bool = False, miroir: bool = False) -> list[dict]:
    """Recadre et classe chaque détection « animal » ; une entrée par détection, dans l'ordre.

    Clés : ``boite``, ``score``, ``classe`` (nom du détecteur) ; et, pour un animal dont la boîte n'est pas
    vide : ``carre`` (recadrage), ``logits`` (codes int8), ``espece``, ``score_espece`` ; ``empreinte`` de
    l'imagette si ``empreintes``. Avec ``miroir``, l'imagette est classée aussi retournée gauche-droite et les
    codes sont ceux de ``codes_avec_miroir`` (firmware compilé avec ``-DPIPELINE_FLIP=ON``).
    """
    classes, especes = det_io["params"]["classes"], cls_io["params"]["classes"]
    taille = cls_io["input"]["shape_nchw"][2]
    resultats = []
    for x1, y1, x2, y2, score, classe in detections:
        entree = {"boite": [float(x1), float(y1), float(x2), float(y2)], "score": float(score),
                  "classe": classes[int(classe)], "espece": None}
        resultats.append(entree)
        if entree["classe"] != ANIMAL:
            continue
        recadrage = crop(image, (x1, y1, x2, y2), taille, cls_io["params"]["crop_margin"])
        if recadrage is None:
            continue
        imagette, carre = recadrage
        logits = np.asarray(classifier(image_codes(imagette, cls_io))).reshape(-1)
        if miroir:
            logits = codes_avec_miroir(logits, classifier(image_codes(imagette[:, ::-1], cls_io)))
        indice, probabilite = best_species(logits, cls_io["outputs"][0]["dequantize_scale"])
        entree.update(carre=list(carre), logits=[int(c) for c in logits], espece=especes[indice],
                      score_espece=probabilite)
        if empreintes:
            entree["empreinte"] = fnv1a(imagette.tobytes())
    return resultats


def run(image: np.ndarray, detector: Callable, classifier: Callable, det_io: dict, cls_io: dict,
        max_det: int = MAX_DETECTIONS, empreintes: bool = False, miroir: bool = False) -> tuple[list[dict], list]:
    """Toute la chaîne sur une image ``[S, S, 3]`` uint8, à la taille d'entrée du détecteur.

    ``detector(codes int8 [1, S, S, 3])`` rend ses sorties int8 en NHWC, dans l'ordre de ``model_io.json`` ;
    ``classifier(codes int8 [1, P, P, 3])`` rend un code int8 par espèce. Renvoie les détections classées
    (``classify_detections``) et les sorties brutes du détecteur.
    """
    taille = det_io["input"]["shape_nchw"][2]
    if image.shape != (taille, taille, 3):
        raise ValueError(f"image {image.shape}, le détecteur attend {(taille, taille, 3)}")
    brutes = [np.asarray(s) for s in detector(image_codes(image, det_io))]
    detections = decode_detections(brutes, det_io, taille, max_det)
    return classify_detections(image, detections, classifier, det_io, cls_io, empreintes, miroir), brutes


def empreinte_vue(image: np.ndarray) -> str:
    """Empreinte d'une image vue par la carte : pour vérifier que deux évaluations portent sur les mêmes octets."""
    return hashlib.sha1(np.ascontiguousarray(image, dtype=np.uint8).tobytes()).hexdigest()[:16]


def _resultats_arrondis(resultats: list[dict]) -> list[dict]:
    """Les détections telles qu'on les garde dans une note : boîte au dixième de pixel, score, classe, espèce, et
    les codes int8 du classifieur s'il y en a (pour rejouer un vote sur plusieurs images, ``mountain.vote``)."""
    return [{"boite": [round(float(v), 1) for v in r["boite"]], "score": round(float(r["score"]), 4),
             "classe": r["classe"], "espece": r.get("espece"),
             **({"logits": [int(c) for c in r["logits"]]} if r.get("logits") is not None else {})}
            for r in resultats]


def noter(resultats: list[dict], reference: list[float]) -> dict:
    """Note d'une image dont on connaît la boîte de référence : nombre de détections, d'animaux, IoU de l'animal
    qui recouvre le mieux la référence et son espèce s'il la recouvre assez (``chaine``, sinon ``None``).

    ``resultats`` : les détections classées de ``classify_detections``, ou celles relues sur la carte, avec les
    mêmes clés ``boite``, ``score``, ``classe`` et ``espece``. Elles sont gardées dans la note, arrondies.
    """
    animaux = [r for r in resultats if r["classe"] == ANIMAL]
    meilleur = max(animaux, key=lambda r: iou(r["boite"], reference), default=None)
    recouvrement = round(float(iou(meilleur["boite"], reference)), 3) if meilleur else 0.0
    return {"detections": len(resultats), "animaux": len(animaux), "iou": recouvrement,
            "chaine": meilleur["espece"] if meilleur and recouvrement >= IOU_RETROUVE else None,
            "resultats": _resultats_arrondis(resultats)}


def bilan(lignes: list[dict]) -> dict:
    """Parts d'images réussies parmi ``lignes`` (une par image : ``espece`` attendue, ``iou``, ``chaine``, et, si
    le classifieur a aussi été mesuré seul, ``origine`` et ``vue``)."""
    def part(condition, sous_ensemble):
        return round(sum(condition(l) for l in sous_ensemble) / len(sous_ensemble), 4) if sous_ensemble else None

    retrouves = [l for l in lignes if l["iou"] >= IOU_RETROUVE]
    resultat = {"images": len(lignes)}
    for cle in ("origine", "vue"):
        if lignes and all(cle in l for l in lignes):
            resultat[f"classifieur_{cle}"] = part(lambda l: l[cle] == l["espece"], lignes)
    resultat["animal_retrouve"] = part(lambda l: l["iou"] >= IOU_RETROUVE, lignes)
    resultat["espece_juste_si_retrouve"] = part(lambda l: l["chaine"] == l["espece"], retrouves)
    resultat["chaine_complete"] = part(lambda l: l["chaine"] == l["espece"], lignes)
    return resultat


def bilans(lignes: list[dict], especes: list[str]) -> dict:
    """Le bilan par taille d'animal (``TRANCHES``, clé ``cote_px`` de chaque ligne) et par espèce."""
    return {"bilan": {nom: bilan([l for l in lignes if bas <= l["cote_px"] < haut]) for nom, bas, haut in TRANCHES},
            "par_espece": {espece: bilan([l for l in lignes if l["espece"] == espece]) for espece in especes},
            "images_avec_plusieurs_animaux_detectes": sum(l["animaux"] > 1 for l in lignes),
            "animaux_detectes_par_image": round(sum(l["animaux"] for l in lignes) / max(1, len(lignes)), 3)}


def noter_boites(resultats: list[dict], references: list[list[float]], cotes_ref: list[float] | None = None) -> dict:
    """Note d'une image dont les animaux sont tracés à la main (``references``, liste vide pour une image sans
    animal), contre les détections ``resultats`` (clés ``boite``, ``classe``, ``espece``).

    ``retrouvees`` : pour chaque boîte de référence, l'espèce donnée par la détection « animal » qui la recouvre
    le mieux si l'IoU atteint ``IOU_RETROUVE`` (``""`` si elle n'a pas été classée), sinon ``None``.
    ``en_trop`` : détections « animal » qui ne recouvrent aucune référence — les fausses alarmes.
    ``cotes_ref`` : côté de chaque animal à une taille de référence commune, mesuré sur la boîte entière de l'image
    d'origine (la vue peut la rogner) ; permet de comparer des entrées de résolutions différentes.
    """
    animaux = [r for r in resultats if r["classe"] == ANIMAL]
    retrouvees = []
    for reference in references:
        meilleur = max(animaux, key=lambda r: iou(r["boite"], reference), default=None)
        trouve = meilleur is not None and iou(meilleur["boite"], reference) >= IOU_RETROUVE
        retrouvees.append((meilleur.get("espece") or "") if trouve else None)
    en_trop = sum(all(iou(r["boite"], reference) < IOU_RETROUVE for reference in references) for r in animaux)
    cotes = [float(min(b[2] - b[0], b[3] - b[1])) for b in references]
    note = {"detections": len(resultats), "animaux": len(animaux), "retrouvees": retrouvees, "en_trop": en_trop,
            "cotes_px": [round(x, 1) for x in cotes], "resultats": _resultats_arrondis(resultats)}
    if cotes_ref is not None:
        note["cotes_ref"] = [round(x, 1) for x in cotes_ref]
    return note


def bilan_boites(lignes: list[dict], cle_cotes: str = "cotes_px") -> dict:
    """Bilan d'images notées par ``noter_boites`` : rappel par boîte et par taille, fausses alarmes sur les images
    sans animal (aucune référence) et sur les autres. ``cle_cotes`` : ``cotes_px`` (vue du modèle) ou ``cotes_ref``."""
    def part(n, total):
        return round(n / total, 4) if total else None

    boites = [(cote, trouvee is not None) for l in lignes for cote, trouvee in zip(l[cle_cotes], l["retrouvees"])]
    vides = [l for l in lignes if not l["cotes_px"]]
    pleines = [l for l in lignes if l["cotes_px"]]
    rappel = {}
    for nom, bas, haut in TRANCHES_BOITES:
        tranche = [trouvee for cote, trouvee in boites if bas <= cote < haut]
        rappel[nom] = {"boites": len(tranche), "retrouvees": sum(tranche), "rappel": part(sum(tranche), len(tranche))}
    return {"images_avec_animal": len(pleines), "rappel": rappel,
            "animaux_en_trop_par_image_avec_animal": part(sum(l["en_trop"] for l in pleines), len(pleines)),
            "images_sans_animal": {"images": len(vides),
                                   "avec_une_detection": sum(l["detections"] > 0 for l in vides),
                                   "avec_un_animal_detecte": sum(l["animaux"] > 0 for l in vides),
                                   "part_avec_un_animal_detecte": part(sum(l["animaux"] > 0 for l in vides),
                                                                       len(vides))}}


def bilan_especes(lignes: list[dict], especes: list[str]) -> dict:
    """Espèce donnée aux animaux retrouvés (``noter_boites``) des images dont le classifieur connaît l'espèce
    (clé ``espece`` de la ligne, parmi ``especes``)."""
    connues = [(l["espece"], trouvee) for l in lignes if l["espece"] in especes for trouvee in l["retrouvees"]]
    retrouvees = [(espece, trouvee) for espece, trouvee in connues if trouvee is not None]
    return {"boites": len(connues), "retrouvees": len(retrouvees),
            "espece_juste": sum(espece == trouvee for espece, trouvee in retrouvees),
            "par_espece": {espece: {"boites": sum(e == espece for e, _ in connues),
                                    "retrouvees": sum(e == espece for e, _ in retrouvees),
                                    "espece_juste": sum(e == espece == t for e, t in retrouvees),
                                    "confondue_avec": {autre: sum(e == espece and t == autre for e, t in retrouvees)
                                                       for autre in especes if autre != espece}}
                           for espece in sorted({e for e, _ in connues})}}
