"""Tests unitaires des références Python de la chaîne de la carte (cf. REQ-008 à REQ-015).

Sans modèle ni artefact : ``pytest tests/test_reference_carte.py``, ou ``python tests/test_reference_carte.py``.
Le décodeur C++ du M55 et les modules ``crop`` et ``vote`` sont comparés à ces références par
``check_yolov10_decode_cpp.py``, ``check_crop_cpp.py`` et ``check_vote_cpp.py``.
"""

import numpy as np

from mountain import chain, vote
from mountain.crop import crop, resize_bilinear, square_rect
from mountain.preprocess import board_box, board_view, camera_resize, square_crop_box, unit_7bit
from mountain.yolov10_decode import REG_MAX, STRIDES, decode, iou

TAILLE = 320


def _sorties_vides(nb_classes=3, fond=-20.0):
    """Sorties brutes sans aucune détection : logits de classe très négatifs, distributions DFL uniformes."""
    sorties = {}
    for s in STRIDES:
        cote = TAILLE // s
        sorties[f"box_p{s}"] = np.zeros((cote, cote, 4 * REG_MAX), dtype=np.float32)
        sorties[f"cls_p{s}"] = np.full((cote, cote, nb_classes), fond, dtype=np.float32)
    return sorties


def _poser(sorties, pas, x, y, ltrb, classe, logit):
    """Place une détection sur l'ancre (x, y) de l'échelle ``pas`` : distances ``ltrb`` en cellules, entières."""
    boite = np.full((4, REG_MAX), -30.0, dtype=np.float32)
    for cote, distance in enumerate(ltrb):
        boite[cote, distance] = 30.0   # distribution concentrée sur un intervalle : l'espérance vaut la distance
    sorties[f"box_p{pas}"][y, x] = boite.ravel()
    sorties[f"cls_p{pas}"][y, x, classe] = logit


def test_aucune_detection():
    assert decode(_sorties_vides()).shape == (0, 6)


def test_boite_score_et_classe():
    sorties = _sorties_vides()
    _poser(sorties, 16, x=5, y=7, ltrb=(2, 1, 3, 4), classe=1, logit=2.0)
    detections = decode(sorties, conf=0.25)
    assert detections.shape == (1, 6)
    x1, y1, x2, y2, score, classe = detections[0]
    # centre de l'ancre : (5,5 ; 7,5) cellules de 16 px
    np.testing.assert_allclose([x1, y1, x2, y2], [(5.5 - 2) * 16, (7.5 - 1) * 16, (5.5 + 3) * 16, (7.5 + 4) * 16],
                               atol=1e-3)
    np.testing.assert_allclose(score, 1 / (1 + np.exp(-2.0)), atol=1e-6)
    assert int(classe) == 1


def test_seuil_tri_et_nombre_maximal():
    sorties = _sorties_vides()
    _poser(sorties, 8, 3, 3, (1, 1, 1, 1), 0, logit=-1.2)    # score 0,23 : sous le seuil de 0,25 (REQ-010)
    _poser(sorties, 8, 9, 9, (1, 1, 1, 1), 0, logit=0.5)
    _poser(sorties, 16, 4, 4, (2, 2, 2, 2), 2, logit=3.0)
    _poser(sorties, 32, 2, 2, (1, 1, 1, 1), 1, logit=1.0)
    detections = decode(sorties, conf=0.25)
    assert len(detections) == 3
    assert list(detections[:, 4]) == sorted(detections[:, 4], reverse=True)
    assert [int(c) for c in detections[:, 5]] == [2, 1, 0]
    assert len(decode(sorties, conf=0.25, max_det=2)) == 2    # REQ-012 : nombre de détections borné


def test_plancher_des_logits_de_classe():
    """Avec un plancher, les sorties valent max(logit, -plancher) + plancher : les détections ne changent pas."""
    sorties = _sorties_vides(fond=-300.0)
    _poser(sorties, 8, 10, 12, (1, 2, 3, 1), 0, logit=-0.9)
    _poser(sorties, 32, 1, 3, (2, 2, 1, 1), 1, logit=2.7)
    plancher = 8.0
    avec = {nom: (np.maximum(t, -plancher) + plancher if nom.startswith("cls") else t) for nom, t in sorties.items()}
    assert min(t.min() for nom, t in avec.items() if nom.startswith("cls")) == 0.0
    np.testing.assert_allclose(decode(avec, cls_floor=plancher), decode(sorties), atol=1e-5)


def test_fusion_des_boites_qui_se_recouvrent():
    """REQ-011 : deux ancres voisines sur le même animal ne donnent qu'une boîte ; une autre classe est gardée."""
    sorties = _sorties_vides()
    _poser(sorties, 16, x=5, y=5, ltrb=(3, 3, 3, 3), classe=0, logit=3.0)
    _poser(sorties, 16, x=6, y=5, ltrb=(4, 3, 2, 3), classe=0, logit=2.0)    # même boîte, vue de l'ancre voisine
    _poser(sorties, 16, x=5, y=6, ltrb=(3, 4, 3, 2), classe=1, logit=1.0)    # même endroit, autre classe
    _poser(sorties, 8, x=30, y=30, ltrb=(2, 2, 2, 2), classe=0, logit=0.5)   # ailleurs
    assert len(decode(sorties)) == 4
    fusionnees = decode(sorties, nms_iou=0.45)
    assert [int(c) for c in fusionnees[:, 5]] == [0, 1, 0]
    np.testing.assert_allclose(fusionnees[0, :4], [40, 40, 136, 136], atol=1e-3)
    # le tampon de candidats du décodeur C++ : seuls les mieux notés sont gardés avant la fusion
    assert len(decode(sorties, nms_iou=0.45, max_candidates=2)) == 1
    assert len(decode(sorties, nms_iou=0.45, max_det=2)) == 2


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0
    np.testing.assert_allclose(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)


def test_carre_de_recadrage():
    # boîte large : le carré prend le grand côté, agrandi de la marge de chaque bord, centré sur la boîte
    gauche, haut, droite, bas = square_crop_box((100, 200, 300, 260), 1000, 800, margin=0.10)
    np.testing.assert_allclose([droite - gauche, bas - haut], [240, 240])
    np.testing.assert_allclose([(gauche + droite) / 2, (haut + bas) / 2], [200, 230])
    # boîte au bord : le carré est ramené dans l'image sans changer de taille
    gauche, haut, droite, bas = square_crop_box((0, 0, 100, 50), 1000, 800, margin=0.10)
    assert (gauche, haut) == (0.0, 0.0) and droite - gauche == bas - haut == 120.0
    # boîte plus grande que l'image : le carré se réduit au petit côté de l'image
    gauche, haut, droite, bas = square_crop_box((0, 0, 1000, 800), 1000, 800, margin=0.10)
    assert droite - gauche == bas - haut == 800 and haut == 0.0


def test_entree_sur_7_bits():
    """La carte envoie code = round(pixel / 255 × 127) : 128 niveaux dans [0, 1]."""
    pixels = np.arange(256, dtype=np.float32) / 255.0
    codes = unit_7bit(pixels) * 127.0
    np.testing.assert_allclose(codes, np.round(codes), atol=1e-4)
    assert codes.min() == 0.0 and round(float(codes.max())) == 127 and len(np.unique(np.round(codes))) == 128


def test_carre_de_la_carte():
    """Le carré de la carte est celui de square_crop_box, arrondi au pixel ; une boîte vide est refusée."""
    boite = (100.3, 80.9, 140.2, 100.4)
    attendu = tuple(round(v) for v in square_crop_box(tuple(float(np.float32(v)) for v in boite), 320, 320,
                                                      float(np.float32(0.10))))
    assert square_rect(boite, 320, 320, 0.10) == attendu
    assert square_rect((-30.0, 10.0, 20.0, 60.0), 320, 320, 0.10)[0] == 0     # ramené dans l'image
    assert square_rect((50.0, 50.0, 50.0, 50.0), 320, 320, 0.10) is None      # vide
    assert square_rect((60.0, 60.0, 50.0, 50.0), 320, 320, 0.10) is None      # à l'envers
    assert square_rect((float("nan"), 0.0, 10.0, 10.0), 320, 320, 0.10) is None


def test_reechantillonnage_bilineaire():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(64, 48, 3), dtype=np.uint8)
    # À la même taille, l'imagette est le carré tel quel
    np.testing.assert_array_equal(resize_bilinear(image, (8, 16, 40, 48), 32), image[16:48, 8:40])
    # Réduction de moitié : chaque pixel est la moyenne de quatre, arrondie au plus proche
    blocs = image[0:32, 0:32].astype(np.int64).reshape(16, 2, 16, 2, 3).sum(axis=(1, 3))
    np.testing.assert_array_equal(resize_bilinear(image, (0, 0, 32, 32), 16), (blocs + 2) // 4)
    # Agrandissement : une image unie le reste, et les valeurs ne sortent pas de celles de la source
    unie = np.full((10, 10, 3), 137, dtype=np.uint8)
    assert (resize_bilinear(unie, (2, 2, 7, 8), 96) == 137).all()
    grande = resize_bilinear(image, (4, 4, 14, 14), 96)
    assert grande.min() >= image[4:14, 4:14].min() and grande.max() <= image[4:14, 4:14].max()
    # Coins : centres de pixels alignés, le pixel du bord est répété
    np.testing.assert_array_equal(grande[0, 0], image[4, 4])
    np.testing.assert_array_equal(grande[-1, -1], image[13, 13])


def _exports_factices(echelle=0.25):
    """model_io.json d'un détecteur et d'un classifieur, réduits à ce que lit mountain.chain."""
    sorties = [{"shape_nchw": [1, canaux, TAILLE // s, TAILLE // s], "dequantize_scale": echelle, "zero_point": 0}
               for s in STRIDES for canaux in (4 * REG_MAX, 3)]
    entree = {"pixel_to_code_scale": 127 / 255, "zero_point": 0}
    det_io = {"input": {**entree, "shape_nchw": [1, 3, TAILLE, TAILLE]}, "outputs": sorties,
              "params": {"classes": ["animal", "person", "vehicle"], "strides": list(STRIDES), "dfl_bins": REG_MAX,
                         "conf_threshold": 0.25, "nms_iou": 0.45, "cls_logit_floor": 0.0}}
    cls_io = {"input": {**entree, "shape_nchw": [1, 3, 96, 96]}, "outputs": [{"dequantize_scale": 0.05, "zero_point": 0}],
              "params": {"classes": ["blaireau", "renard", "sanglier"], "crop_margin": 0.10}}
    return det_io, cls_io


def test_chaine_detecteur_puis_classifieur():
    """Un animal et une personne : seul l'animal passe au classifieur, avec l'imagette de mountain.crop."""
    det_io, cls_io = _exports_factices()
    sorties = _sorties_vides()
    _poser(sorties, 16, x=5, y=7, ltrb=(2, 1, 3, 4), classe=0, logit=3.0)     # animal
    _poser(sorties, 8, x=30, y=10, ltrb=(1, 1, 1, 1), classe=1, logit=1.0)    # personne
    # Sorties int8 du détecteur dans l'ordre de model_io.json : par pas, boîtes puis classes
    codes = [np.clip(np.round(sorties[f"{genre}_p{s}"] / 0.25), -128, 127).astype(np.int8)[None]
             for s in STRIDES for genre in ("box", "cls")]
    image = np.random.default_rng(1).integers(0, 256, size=(TAILLE, TAILLE, 3), dtype=np.uint8)
    imagettes = []

    def classifieur(entree):
        imagettes.append(entree)
        return np.array([-20, 35, 10], dtype=np.int8)

    resultats, brutes = chain.run(image, lambda entree: codes, classifieur, det_io, cls_io, empreintes=True)
    assert len(brutes) == 6 and [r["classe"] for r in resultats] == ["animal", "person"]
    animal, personne = resultats
    np.testing.assert_allclose(animal["boite"], [(5.5 - 2) * 16, (7.5 - 1) * 16, (5.5 + 3) * 16, (7.5 + 4) * 16], atol=1e-3)
    assert animal["espece"] == "renard" and animal["logits"] == [-20, 35, 10]
    np.testing.assert_allclose(animal["score_espece"], 1 / (1 + np.exp(-55 * 0.05) + np.exp(-25 * 0.05)), rtol=1e-5)
    assert personne["espece"] is None and len(imagettes) == 1
    # L'imagette reçue par le classifieur est celle de mountain.crop, en codes sur 7 bits
    imagette, carre = crop(image, animal["boite"], 96, 0.10)
    assert animal["carre"] == list(carre) and animal["empreinte"] == chain.fnv1a(imagette.tobytes())
    np.testing.assert_array_equal(imagettes[0][0], np.round(imagette / 255.0 * 127.0).astype(np.int8))


def test_codes_avec_miroir():
    """Demi-somme arrondie vers le bas, comme le décalage arithmétique du firmware (-DPIPELINE_FLIP=ON)."""
    a = np.array([127, -128, 3, -3, 0, 5], dtype=np.int8)
    b = np.array([127, -127, -4, 2, 1, 6], dtype=np.int8)
    np.testing.assert_array_equal(chain.codes_avec_miroir(a, b), [127, -128, -1, -1, 0, 5])


def test_chaine_avec_miroir():
    """Avec miroir, le classifieur reçoit l'imagette puis son retournement gauche-droite, et l'espèce vient de
    la demi-somme des deux sorties."""
    det_io, cls_io = _exports_factices()
    sorties = _sorties_vides()
    _poser(sorties, 16, x=5, y=7, ltrb=(2, 1, 3, 4), classe=0, logit=3.0)
    codes = [np.clip(np.round(sorties[f"{genre}_p{s}"] / 0.25), -128, 127).astype(np.int8)[None]
             for s in STRIDES for genre in ("box", "cls")]
    image = np.random.default_rng(2).integers(0, 256, size=(TAILLE, TAILLE, 3), dtype=np.uint8)
    imagettes, reponses = [], [np.array([30, 20, -5], dtype=np.int8), np.array([-10, 21, 0], dtype=np.int8)]

    def classifieur(entree):
        imagettes.append(entree)
        return reponses[len(imagettes) - 1]

    resultats, _ = chain.run(image, lambda entree: codes, classifieur, det_io, cls_io, miroir=True)
    assert len(imagettes) == 2
    np.testing.assert_array_equal(imagettes[1][0], imagettes[0][0][:, ::-1])
    assert resultats[0]["logits"] == [10, 20, -3] and resultats[0]["espece"] == "renard"


def test_chaine_sans_detection():
    """Image vide, le cas le plus fréquent sur le terrain : le classifieur n'est pas appelé."""
    det_io, cls_io = _exports_factices()
    codes = [np.clip(np.round(t / 0.25), -128, 127).astype(np.int8)[None]
             for s in STRIDES for t in (_sorties_vides()[f"box_p{s}"], _sorties_vides()[f"cls_p{s}"])]

    def classifieur(entree):
        raise AssertionError("classifieur appelé sans détection")

    resultats, _ = chain.run(np.zeros((TAILLE, TAILLE, 3), dtype=np.uint8), lambda entree: codes, classifieur, det_io, cls_io)
    assert resultats == []


def test_note_et_bilan_de_la_chaine():
    """Un animal est retrouvé si une détection « animal » recouvre la référence (IoU >= 0,5) ; son espèce ne
    compte que dans ce cas. Les détections d'une autre classe ne comptent pas."""
    reference = [100.0, 100.0, 200.0, 200.0]
    dessus = {"boite": [102.0, 98.0, 201.0, 203.0], "score": 0.8, "classe": "animal", "espece": "renard"}
    a_cote = {"boite": [150.0, 150.0, 260.0, 260.0], "score": 0.9, "classe": "animal", "espece": "blaireau"}
    personne = {"boite": [100.0, 100.0, 200.0, 200.0], "score": 0.9, "classe": "person", "espece": None}
    trouve = chain.noter([a_cote, dessus, personne], reference)
    assert (trouve["detections"], trouve["animaux"], trouve["chaine"]) == (3, 2, "renard") and trouve["iou"] > 0.9
    manque = chain.noter([a_cote, personne], reference)
    assert manque["chaine"] is None and 0 < manque["iou"] < 0.5
    assert chain.noter([], reference) == {"detections": 0, "animaux": 0, "iou": 0.0, "chaine": None, "resultats": []}

    lignes = [{"espece": "renard", "cote_px": 100.0, **trouve}, {"espece": "blaireau", "cote_px": 250.0, **manque},
              {"espece": "blaireau", "cote_px": 40.0, **trouve}]
    bilans = chain.bilans(lignes, ["blaireau", "renard"])
    toutes = bilans["bilan"]["toutes"]
    assert toutes["images"] == 3 and abs(toutes["animal_retrouve"] - 2 / 3) < 1e-3
    assert toutes["espece_juste_si_retrouve"] == 0.5 and abs(toutes["chaine_complete"] - 1 / 3) < 1e-3
    assert bilans["bilan"]["cote >= 192 px"] == {"images": 1, "animal_retrouve": 0.0, "espece_juste_si_retrouve": None,
                                                 "chaine_complete": 0.0}
    assert bilans["par_espece"]["renard"]["chaine_complete"] == 1.0
    assert "classifieur_vue" not in toutes   # mesure absente des lignes relues sur la carte


def test_boites_annotees_et_images_vides():
    """Images de pièges photographiques : rappel par boîte tracée à la main, et fausses alarmes — toute détection
    « animal » sur une image sans animal, ou qui ne recouvre aucune boîte."""
    renard = {"boite": [100.0, 100.0, 160.0, 140.0], "score": 0.8, "classe": "animal", "espece": "renard"}
    ailleurs = {"boite": [10.0, 10.0, 40.0, 40.0], "score": 0.4, "classe": "animal", "espece": None}
    personne = {"boite": [200.0, 200.0, 300.0, 300.0], "score": 0.9, "classe": "person", "espece": None}
    deux = chain.noter_boites([renard, ailleurs, personne], [[101.0, 99.0, 161.0, 141.0], [250.0, 20.0, 270.0, 40.0]])
    assert deux["retrouvees"] == ["renard", None] and deux["en_trop"] == 1 and deux["cotes_px"] == [42.0, 20.0]
    assert (deux["detections"], deux["animaux"]) == (3, 2)
    non_classe = chain.noter_boites([ailleurs], [[12.0, 11.0, 41.0, 39.0]])
    assert non_classe["retrouvees"] == [""] and non_classe["en_trop"] == 0
    vide_calme = chain.noter_boites([personne], [])
    vide_alarme = chain.noter_boites([ailleurs], [])
    assert vide_calme["en_trop"] == 0 and vide_alarme["en_trop"] == 1 and vide_alarme["retrouvees"] == []
    assert vide_alarme["resultats"] == [{"boite": [10.0, 10.0, 40.0, 40.0], "score": 0.4, "classe": "animal",
                                         "espece": None}]

    bilan = chain.bilan_boites([deux, non_classe, vide_calme, vide_alarme])
    assert bilan["rappel"]["toutes"] == {"boites": 3, "retrouvees": 2, "rappel": 0.6667}
    assert bilan["rappel"]["cote < 24 px"] == {"boites": 1, "retrouvees": 0, "rappel": 0.0}
    assert bilan["rappel"]["24 <= cote < 48 px"]["rappel"] == 1.0
    assert bilan["images_avec_animal"] == 2 and bilan["animaux_en_trop_par_image_avec_animal"] == 0.5
    assert bilan["images_sans_animal"] == {"images": 2, "avec_une_detection": 2, "avec_un_animal_detecte": 1,
                                           "part_avec_un_animal_detecte": 0.5}


def test_boite_dans_la_vue_de_la_carte():
    """La boîte suit le carré central : décalée du bord rogné, réduite, bornée ; écartée si elle sort de la vue."""
    assert board_box((500, 100, 700, 300), 1600, 1200, 300) == [75.0, 25.0, 125.0, 75.0]
    assert board_box((100, 0, 400, 300), 1600, 1200, 300) == [0.0, 0.0, 50.0, 75.0]   # deux tiers visibles
    assert board_box((0, 0, 400, 300), 1600, 1200, 300) == [0.0, 0.0, 50.0, 75.0]     # la moitié : gardée
    assert board_box((0, 0, 350, 300), 1600, 1200, 300) is None                        # moins de la moitié


def _reduction_du_pilote(source, cote):
    """resize_image_RGB565 du SDK (image_processing.c), transcrite pixel par pixel sur des entiers."""
    hauteur, largeur, _ = source.shape
    pas_x, pas_y, sortie = (largeur << 14) // cote, (hauteur << 14) // cote, np.zeros((cote, cote, 3), dtype=np.uint8)
    for y in range(cote):
        cumul_y = (1 << 13) + pas_y * y
        y0, fy = cumul_y >> 14, cumul_y & 0x3FFF
        y1 = min(y0 + 1, hauteur - 1)
        for x in range(cote):
            cumul_x = (1 << 13) + pas_x * x
            x0, fx = cumul_x >> 14, cumul_x & 0x3FFF
            x1 = min(x0 + 1, largeur - 1)
            for c in range(3):
                haut = (int(source[y0, x0, c]) * (16384 - fx) + int(source[y0, x1, c]) * fx + 8192) >> 14
                bas = (int(source[y1, x0, c]) * (16384 - fx) + int(source[y1, x1, c]) * fx + 8192) >> 14
                sortie[y, x, c] = (haut * (16384 - fy) + bas * fy + 8192) >> 14
    return sortie


def test_reduction_de_la_camera():
    """camera_resize suit le pilote du SDK : RGB565 ramené à 8 bits, puis bilinéaire en virgule fixe, sans filtre."""
    tirage = np.random.default_rng(3)
    carre = tirage.integers(0, 256, size=(90, 90, 3), dtype=np.uint8)
    r, g, b = carre[..., 0] >> 3, carre[..., 1] >> 2, carre[..., 2] >> 3
    rgb565 = np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], axis=-1).astype(np.uint8)
    assert np.array_equal(camera_resize(carre, 40), _reduction_du_pilote(rgb565, 40))
    # Une image unie reste unie, à la valeur que rend le RGB565 (bits de poids fort recopiés)
    uni = np.full((72, 72, 3), (200, 100, 50), dtype=np.uint8)
    assert np.array_equal(camera_resize(uni, 32), np.broadcast_to(np.uint8([206, 101, 49]), (32, 32, 3)))
    # Départ à un demi-pixel : d'un facteur 2, chaque pixel est la moyenne de ses quatre sources (damier -> gris) ;
    # d'un facteur 4, seules quatre sources sur seize comptent (pas de filtre) : des bandes de 2 px se replient
    damier = (np.indices((64, 64)).sum(axis=0) % 2 * 255).astype(np.uint8)[..., None].repeat(3, axis=2)
    assert camera_resize(damier, 32).std() < 1.0 and 120 < camera_resize(damier, 32).mean() < 136
    bandes = np.zeros((64, 64, 3), dtype=np.uint8)
    bandes[:, 0::4] = bandes[:, 1::4] = 255                      # moyenne 127,5 ; le pilote ne lit que les blanches
    assert camera_resize(bandes, 16).min() == 255
    from PIL import Image

    vue, _ = board_view(Image.fromarray(carre), 48, camera=True)
    assert vue.shape == (48, 48, 3) and vue.dtype == np.uint8


def test_empreinte_de_vue():
    """L'empreinte ne dépend que des octets de l'image."""
    image = np.arange(TAILLE * TAILLE * 3, dtype=np.uint32).astype(np.uint8).reshape(TAILLE, TAILLE, 3)
    assert chain.empreinte_vue(image) == chain.empreinte_vue(image.copy())
    autre = image.copy()
    autre[0, 0, 0] ^= 1
    assert chain.empreinte_vue(image) != chain.empreinte_vue(autre)


def _codes(*lignes):
    return np.array(lignes, dtype=np.int8)


def test_vote_cumul_tronque_vers_zero():
    """Une piste appariée cumule sum x keep / 256 + codes, divisions tronquées vers zéro (cf. REQ-014)."""
    etat, reglage, boite = vote.State(), vote.Config(), [[10, 10, 60, 90]]
    assert vote.update(etat, reglage, boite, _codes([-7, 100, 5])) == [vote.Vote(0, 1, 95, 256)]
    assert etat.active.tolist() == [True] + [False] * 7 and etat.hits[0] == 1 and etat.age[0] == 0
    assert vote.update(etat, reglage, boite, _codes([-7, 100, 5])) == [vote.Vote(0, 1, 95, 448)]
    # -7 x 192 / 256 = -5,25 : -5 une fois tronqué (-6 avec le // de Python) ; 5 x 192 / 256 = 3,75 : 3
    assert etat.sum[0, :4].tolist() == [-12, 175, 8, 0] and etat.weight[0] == 448 and etat.hits[0] == 2
    # Marge : (175 - 8) x 256 / 448 = 95,4 : 95. La piste suit la boîte de la dernière détection appariée
    assert vote.update(etat, reglage, [[12, 11, 61, 92]], _codes([0, 0, 0])) == [vote.Vote(0, 1, 54, 592)]
    assert etat.sum[0, :3].tolist() == [-9, 131, 6] and etat.box[0].tolist() == [12, 11, 61, 92]
    # keep = 0 : aucune mémoire ; keep = 256 : aucun oubli
    for keep, attendu in ((0, [1, 2]), (256, [3, 6])):
        etat = vote.State()
        for _ in range(3):
            vote.update(etat, vote.Config(keep=keep), boite, _codes([1, 2]))
        assert etat.sum[0, :2].tolist() == attendu and etat.weight[0] == (256 if keep == 0 else 768)


def test_vote_lisse_une_erreur_isolee():
    """Une image où le classifieur se trompe ne change pas l'espèce votée, et la marge le montre (cf. REQ-015)."""
    etat, reglage, boite = vote.State(), vote.Config(), [[100, 100, 180, 160]]
    for _ in range(4):
        (resultat,) = vote.update(etat, reglage, boite, _codes([-50, 90, -60]))
        assert resultat.species == 1 and 139 <= resultat.margin <= 140   # 90 - (-50), aux troncatures près
    (resultat,) = vote.update(etat, reglage, boite, _codes([110, -20, -60]))      # seule, cette image dirait 0
    assert resultat.species == 1 and 0 < resultat.margin < 140
    # L'erreur répétée finit par l'emporter : le vote suit un vrai changement
    especes = [vote.update(etat, reglage, boite, _codes([110, -20, -60]))[0].species for _ in range(4)]
    assert especes[-1] == 0
    # À égalité de cumul, la première classe ; une seule classe : marge nulle
    assert vote.update(vote.State(), reglage, boite, _codes([5, 9, 9]))[0][1:3] == (1, 0)
    assert vote.update(vote.State(), reglage, boite, _codes([-128]))[0] == vote.Vote(0, 0, 0, 256)


def test_vote_iou_en_simple_precision():
    """IoU en float32, nul pour une boîte vide ou à l'envers ; l'appariement se fait à IoU >= iou_min."""
    assert vote.iou([0, 0, 30, 10], [10, 0, 40, 10]) == np.float32(0.5)
    assert isinstance(vote.iou([0, 0, 30, 10], [10, 0, 40, 10]), np.float32)
    assert vote.iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0 and vote.iou([0, 0, 10, 10], [5, 5, 5, 5]) == 0
    assert vote.iou([0, 0, 10, 10], [8, 8, 2, 2]) == 0 and vote.iou([3, 3, 3, 3], [3, 3, 3, 3]) == 0
    # Un tiers en simple précision n'est pas le tiers en double : le calcul suit bien la carte
    tiers = vote.iou([0, 0, 20, 10], [10, 0, 30, 10])
    assert tiers == np.float32(1) / np.float32(3) and float(tiers) != 1 / 3
    # Au seuil exactement : appariée ; juste en dessous : nouvelle piste
    for decalage, piste in ((10, 0), (10.001, 1)):
        etat = vote.State()
        vote.update(etat, vote.Config(iou_min=0.5), [[0, 0, 30, 10]], _codes([1, 2]))
        (resultat,) = vote.update(etat, vote.Config(iou_min=0.5), [[decalage, 0, 30 + decalage, 10]], _codes([1, 2]))
        assert resultat.track == piste
    # Deux pistes : chacune reprend sa détection quel que soit l'ordre ; deux détections sur la même boîte ne
    # s'apparient pas à la même piste
    etat, reglage = vote.State(), vote.Config()
    vote.update(etat, reglage, [[0, 0, 50, 50], [200, 200, 260, 280]], _codes([1, 0], [0, 1]))
    votes = vote.update(etat, reglage, [[202, 199, 261, 280], [1, 1, 50, 51]], _codes([0, 1], [1, 0]))
    assert [v.track for v in votes] == [1, 0] and etat.hits[:2].tolist() == [2, 2]
    votes = vote.update(etat, reglage, [[0, 0, 50, 50], [0, 0, 50, 50]], _codes([1, 0], [1, 0]))
    assert [v.track for v in votes] == [0, 2] and etat.hits[:3].tolist() == [3, 2, 1] and etat.age[1] == 1


def test_vote_piste_perdue_puis_retrouvee():
    """Une piste attend max_age images sans détection, puis est abandonnée et remise à zéro."""
    reglage, boite, codes = vote.Config(max_age=2), [[40, 40, 100, 120]], _codes([30, -10])
    etat = vote.State()
    vote.update(etat, reglage, boite, codes)
    for age in (1, 2):                                       # images sans animal : la piste vieillit
        assert vote.update(etat, reglage, np.zeros((0, 4)), np.zeros((0, 2))) == []
        assert etat.active[0] and etat.age[0] == age and etat.sum[0, 0] == 30
    (resultat,) = vote.update(etat, reglage, boite, codes)   # revient à temps : même piste, cumul repris
    assert resultat == vote.Vote(0, 0, 39, 448) and etat.age[0] == 0 and etat.hits[0] == 2
    for _ in range(3):                                       # une image de trop : abandonnée
        vote.update(etat, reglage, [], [])
    vide = vote.State()
    assert all(np.array_equal(getattr(etat, champ), getattr(vide, champ))
               for champ in ("active", "box", "sum", "weight", "age", "hits"))
    (resultat,) = vote.update(etat, reglage, boite, codes)   # revient trop tard : le cumul repart de ses seuls codes
    assert resultat == vote.Vote(0, 0, 40, 256) and etat.hits[0] == 1


def test_vote_plus_de_detections_que_de_pistes():
    """Pistes toutes prises : la détection de trop vote avec ses seuls codes ; sinon la plus ancienne cède."""
    reglage = vote.Config()
    boites = np.array([[30 * i, 0, 30 * i + 20, 20] for i in range(vote.MAX_TRACKS + 2)], dtype=np.float32)
    codes = np.tile(_codes([10, -10, 0]), (len(boites), 1))
    codes[-1] = [-128, 127, 100]
    etat = vote.State()
    votes = vote.update(etat, reglage, boites, codes)
    assert [v.track for v in votes] == list(range(vote.MAX_TRACKS)) + [-1, -1]
    assert votes[-1] == vote.Vote(-1, 1, 27, 256) and etat.active.all() and (etat.hits == 1).all()
    # Image suivante : les pistes 2 et 5 sont revues, puis une boîte nouvelle. Les six autres ont le même âge ;
    # elle remplace celle de plus petit hits, et à égalité de plus petit indice
    etat.hits[[0, 1]] = 4
    votes = vote.update(etat, reglage, [boites[2], boites[5], [0, 200, 50, 260]], codes[:3])
    assert [v.track for v in votes] == [2, 5, 3] and votes[2].weight == 256
    assert etat.hits.tolist() == [4, 4, 2, 1, 1, 2, 1, 1] and etat.age.tolist() == [1, 1, 0, 0, 1, 0, 1, 1]
    # L'âge passe avant hits : la plus ancienne est remplacée malgré ses 4 appariements
    etat.age[1] = 3
    (resultat,) = vote.update(etat, reglage, [[100, 200, 150, 260]], codes[:1])
    assert resultat.track == 1 and etat.age[1] == 0 and etat.hits[1] == 1


if __name__ == "__main__":
    for nom, fonction in list(globals().items()):
        if nom.startswith("test_"):
            fonction()
            print("ok", nom)
