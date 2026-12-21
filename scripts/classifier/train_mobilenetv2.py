#!/usr/bin/env python3
# Entraîne le classifieur MobileNetV2 destiné à la carte et exporte son ONNX (cf. REQ-014, REQ-016, REQ-027).
#
# Réglages : configs/classifier_mobilenetv2.yaml. Jeu d'images : scripts/classifier/build_dataset_inat.py.
# Le modèle (mountain.mobilenetv2) prend une entrée dans [0, 1] et n'a que des opérateurs que la chaîne
# Aidge -> TOSA -> Vela sait exporter.
#
# Ce que voit le modèle pendant l'entraînement se rapproche de ce qu'il verra sur la carte :
#   * recadrage carré autour de la boîte du détecteur (mountain.preprocess.square_crop_box), avec une marge et un
#     centre tirés au hasard, car la boîte du détecteur int8 de la carte ne sera pas celle du jeu de données ;
#   * réduction avec ou sans filtre anti-repliement (la caméra de la carte réduit sans filtre), et parfois une
#     image volontairement floue, comme un animal lointain agrandi ;
#   * images en niveaux de gris de temps en temps, comme les prises de nuit en infrarouge ;
#   * entrée arrondie sur 7 bits, comme le fait le runtime du SDK.
#
# Le meilleur modèle est choisi sur l'ensemble de validation ; l'ensemble de test n'est lu qu'une fois, à la fin.
# Sorties, dans models/classifier_mobilenetv2/<nom>/ : model.onnx, classes.json, metrics.json, best.pt.
#
#   python scripts/classifier/train_mobilenetv2.py [--size 96] [--seed 0] [--especes alpes10]
#
# Pour gagner en précision sans changer le modèle de la carte (cf. REQ-016) :
#   --ema 0.999          moyenne glissante des poids : c'est elle qui est évaluée, retenue et exportée ;
#   --mixup 0.2          mélange de deux images et de leurs étiquettes (paramètre de la loi bêta) ;
#   --arch NOM           autre largeur de MobileNetV2 (noms de timm), à vérifier ensuite contre les budgets ;
#   --distiller NOM      distillation : un « professeur », grand modèle entraîné sur les mêmes images par
#                        --professeur, voit chaque image en plus grand et donne ses probabilités en cible.
#   python scripts/classifier/train_mobilenetv2.py --professeur convnext_tiny --size 192 --epochs 30 --lr 2e-4
#   python scripts/classifier/train_mobilenetv2.py --size 128 --distiller alpes10_prof_convnext_tiny_192_g0
# Un professeur n'est pas exporté en ONNX : il ne va pas sur la carte.
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from mountain import config, paths
from mountain.augment_terrain import degrader_terrain
from mountain.mobilenetv2 import Classifieur, Professeur, exporter_onnx
from mountain.preprocess import classifier_crop_input, square_crop_box


def lire_sources(dossier, especes, score_min):
    """Lignes de sources.csv par ensemble : (chemin, boîte dans l'image stockée, indice de classe)."""
    ensembles = {"train": [], "val": [], "test": []}
    with open(dossier / "sources.csv", encoding="utf-8") as f:
        for l in csv.DictReader(f):
            if l["espece"] in especes and float(l["score"]) >= score_min:
                boite = tuple(float(l[k]) for k in ("x1", "y1", "x2", "y2"))
                ensembles[l["ensemble"]].append((dossier / l["fichier"], boite, especes.index(l["espece"])))
    return ensembles


class Imagettes(Dataset):
    """Imagettes d'un ensemble. Avec ``taille_haute``, l'entraînement rend aussi la vue du professeur."""

    def __init__(self, lignes, taille, marge, entrainement, taille_haute=0, terrain=0.0):
        self.terrain = terrain  # probabilité de l'augmentation « piège photo » (0 : aucune)
        self.lignes, self.taille, self.marge, self.entrainement = lignes, taille, marge, entrainement
        self.taille_haute = taille_haute
        self.couleur = v2.Compose([
            v2.RandomHorizontalFlip(0.5),
            v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
            v2.RandomGrayscale(0.15),
        ])
        self.effacement = v2.RandomErasing(p=0.2, scale=(0.02, 0.12))

    def __len__(self):
        return len(self.lignes)

    def __getitem__(self, i):
        chemin, boite, classe = self.lignes[i]
        if not self.entrainement:
            # Imagette telle que la carte la verra ; même pré-traitement que scripts/npu/sdk_export_classifier.py
            return torch.from_numpy(classifier_crop_input(chemin, boite, self.taille, self.marge)[0]), classe

        img = Image.open(chemin).convert("RGB")
        # Boîte déplacée et marge tirées au hasard : la boîte de la carte ne sera pas celle-ci
        x1, y1, x2, y2 = boite
        dx, dy = (random.uniform(-0.10, 0.10) * (x2 - x1), random.uniform(-0.10, 0.10) * (y2 - y1))
        carre = square_crop_box((x1 + dx, y1 + dy, x2 + dx, y2 + dy), img.width, img.height,
                                random.uniform(0.0, 0.25))
        x = v2.functional.pil_to_tensor(img.crop(tuple(round(v) for v in carre))).float().div(255.0)[None]
        haute = None
        if self.taille_haute:
            # Vue du professeur : le même recadrage en plus grand, mêmes retournement et couleurs que l'élève, sans
            # les dégradations (flou, effacement) que seul l'élève subit
            haute = F.interpolate(x, size=(self.taille_haute, self.taille_haute), mode="bilinear", antialias=True)
            haute = self.couleur(haute[0].clamp(0.0, 1.0)).clamp(0.0, 1.0)
            x = haute[None]
        # Animal lointain : image d'abord réduite sous la taille d'entrée, donc floue une fois agrandie
        if random.random() < 0.3:
            petit = max(24, round(self.taille * random.uniform(0.35, 0.9)))
            x = F.interpolate(x, size=(petit, petit), mode="bilinear", antialias=True)
        x = F.interpolate(x, size=(self.taille, self.taille), mode="bilinear", antialias=random.random() < 0.5)[0]
        if haute is not None:
            x = self.effacement(x.clamp(0.0, 1.0)).clamp(0.0, 1.0)
            if self.terrain and random.random() < self.terrain:
                x = degrader_terrain(x)
            return torch.round(x * 127.0) / 127.0, haute, classe
        x = self.effacement(self.couleur(x.clamp(0.0, 1.0))).clamp(0.0, 1.0)
        if self.terrain and random.random() < self.terrain:
            x = degrader_terrain(x)
        return torch.round(x * 127.0) / 127.0, classe


@torch.no_grad()
def evaluer(modele, charge, nb_classes, device):
    """Matrice de confusion (lignes : classe vraie, colonnes : classe prédite)."""
    modele.eval()
    confusion = np.zeros((nb_classes, nb_classes), dtype=np.int64)
    for x, y in charge:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sortie = modele(x.to(device, non_blocking=True))
        for vrai, predit in zip(y.numpy(), sortie.flatten(1).argmax(1).cpu().numpy()):
            confusion[vrai, predit] += 1
    return confusion


def precisions(confusion):
    """Top-1 global, et moyenne des rappels par classe (insensible au déséquilibre des effectifs)."""
    par_classe = np.diag(confusion) / np.maximum(confusion.sum(1), 1)
    return float(np.trace(confusion) / max(confusion.sum(), 1)), float(par_classe.mean()), par_classe.tolist()


def charger_professeur(nom, especes, device):
    """Professeur déjà entraîné (--professeur), figé : (modèle, côté de son entrée)."""
    dossier = paths.CLASSIFIER_MBV2_DIR / nom
    mesures = json.loads((dossier / "metrics.json").read_text(encoding="utf-8"))
    if json.loads((dossier / "classes.json").read_text(encoding="utf-8")) != especes:
        raise SystemExit(f"{nom} n'a pas été entraîné sur les mêmes espèces")
    if not mesures.get("professeur"):
        raise SystemExit(f"{nom} n'est pas un professeur (entraînement sans --professeur)")
    modele = Professeur(len(especes), mesures["architecture"], pretrained=False)
    modele.load_state_dict(torch.load(dossier / "best.pt"))
    for parametre in modele.parameters():
        parametre.requires_grad_(False)
    return modele.to(device).to(memory_format=torch.channels_last).eval(), mesures["taille"]


def main():
    ap = argparse.ArgumentParser(description="Entraîne le classifieur MobileNetV2 de la carte et exporte son ONNX")
    ap.add_argument("--config", type=Path, default=paths.CLASSIFIER_MBV2_CONFIG)
    ap.add_argument("--size", type=int, help="côté de l'entrée (défaut : input_size de la configuration)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, help="défaut : training.epochs")
    ap.add_argument("--score-min", type=float, default=0.0, help="score minimal du détecteur pour garder une image")
    ap.add_argument("--especes", help="liste d'espèces (défaut : dataset.species_list de la configuration)")
    ap.add_argument("--name", help="défaut : <liste>_<architecture>_<taille>[_options]_g<graine>")
    ap.add_argument("--arch", help="architecture timm de l'élève (défaut : model.architecture de la configuration)")
    ap.add_argument("--lr", type=float, help="défaut : training.lr")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="décroissance de la moyenne glissante des poids (0 : aucune)")
    ap.add_argument("--mixup", type=float, default=0.0, help="paramètre de la loi bêta du mélange d'images (0 : aucun)")
    ap.add_argument("--terrain", type=float, default=0.0,
                    help="probabilité de dégrader l'imagette de l'élève (gris/IR, flou, bruit, faible contraste ; 0 : aucune)")
    ap.add_argument("--professeur", metavar="ARCH",
                    help="entraîne un professeur de cette architecture timm, au lieu du modèle de la carte")
    ap.add_argument("--distiller", metavar="NOM", help="nom d'un professeur déjà entraîné, à distiller dans l'élève")
    ap.add_argument("--kd-alpha", type=float, default=0.7, help="poids de la perte de distillation")
    ap.add_argument("--kd-temperature", type=float, default=2.0)
    ap.add_argument("--fond", type=Path, metavar="DOSSIER",
                    help="dossier de négatifs (manifeste.json de recolter_fond2.py) : ajoute une dernière classe « fond »")
    ap.add_argument("--fond-rep", type=int, default=4,
                    help="répétitions, à l'entraînement, des négatifs du détecteur (missouri_detecteur), rares (défaut 4)")
    args = ap.parse_args()
    if args.professeur and (args.distiller or args.arch):
        ap.error("--professeur entraîne un professeur : sans --distiller ni --arch")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    reglages = cfg["training"]
    liste, especes = config.species_list(cfg, args.especes)
    especes = list(especes)
    taille = args.size or cfg["input_size"]
    epoques = args.epochs or reglages["epochs"]
    architecture = args.professeur or args.arch or cfg["model"]["architecture"]
    options = "".join(suffixe for actif, suffixe in ((args.ema, "_ema"), (args.mixup, "_mix"), (args.terrain, "_nuit"), (args.distiller, "_kd"))
                      if actif)
    nom = args.name or (f"{liste}_prof_{architecture}_{taille}{options}_g{args.seed}" if args.professeur
                        else f"{liste}_{architecture}_{taille}{options}_g{args.seed}")
    sortie = paths.CLASSIFIER_MBV2_DIR / nom
    sortie.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise SystemExit("GPU CUDA introuvable : voir scripts/classifier/env_gpu.sh")
    device = torch.device("cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    ensembles = lire_sources(paths.INAT_DATASETS / cfg["dataset"]["name"], especes, args.score_min)
    nb_especes = len(especes)
    especes_prof = list(especes)
    if args.fond:
        # Classe « fond » : imagettes déjà recadrées en 128 ; boîte = image entière ; l'ensemble vient du manifeste
        especes.append("fond")
        for x in json.loads((args.fond / "manifeste.json").read_text(encoding="utf-8"))["imagettes"]:
            ligne = (args.fond / x["fichier"], (0.0, 0.0, 128.0, 128.0), nb_especes)
            ensembles[x["ensemble"]] += [ligne] * (args.fond_rep if x["ensemble"] == "train" and x["source"] in ("missouri_detecteur", "wsu_detecteur") else 1)
    effectifs = {k: np.bincount([c for _, _, c in v], minlength=len(especes)).tolist() for k, v in ensembles.items()}
    print(f"{nom} : entrée {taille}, classes {especes}, effectifs {effectifs}", flush=True)

    professeur, taille_haute = charger_professeur(args.distiller, especes_prof, device) if args.distiller else (None, 0)

    def charge(ensemble, entrainement):
        return DataLoader(Imagettes(ensembles[ensemble], taille, cfg["crop_margin"], entrainement,
                                    taille_haute if entrainement else 0, args.terrain if entrainement else 0.0),
                          batch_size=reglages["batch_size"], shuffle=entrainement, drop_last=entrainement,
                          num_workers=reglages["num_workers"], pin_memory=True, persistent_workers=True)

    charge_train, charge_val, charge_test = charge("train", True), charge("val", False), charge("test", False)

    if args.professeur:
        modele = Professeur(len(especes), architecture, cfg["model"]["pretrained"])
    else:
        modele = Classifieur(len(especes), architecture, cfg["model"]["pretrained"], cfg["model"]["dropout"])
    modele = modele.to(device).to(memory_format=torch.channels_last)
    # Moyenne glissante des poids (et des statistiques de BatchNorm) : c'est elle qu'on évalue et qu'on garde
    moyenne_glissante = None
    if args.ema:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        moyenne_glissante = AveragedModel(modele, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)
    # Poids par classe : les espèces n'ont pas le même nombre d'images
    # (avec « fond » : poids équilibré comme les espèces, calculé sur les effectifs après répétition des négatifs du détecteur)
    poids = torch.tensor(sum(effectifs["train"]) / (len(especes) * np.maximum(effectifs["train"], 1)),
                         dtype=torch.float32, device=device)
    perte = nn.CrossEntropyLoss(weight=poids, label_smoothing=reglages["label_smoothing"])
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=args.lr or reglages["lr"],
                                   weight_decay=reglages["weight_decay"])
    pas_total, pas_chauffe = epoques * len(charge_train), reglages["warmup_epochs"] * len(charge_train)
    # Montée linéaire puis décroissance en cosinus
    planification = torch.optim.lr_scheduler.LambdaLR(optimiseur, lambda p: (p + 1) / pas_chauffe if p < pas_chauffe
                                                      else 0.5 * (1 + math.cos(math.pi * (p - pas_chauffe) / max(1, pas_total - pas_chauffe))))

    debut, meilleur, historique = time.time(), {"moyenne_par_classe": -1.0}, []
    for epoque in range(1, epoques + 1):
        modele.train()
        cumul, vus = 0.0, 0
        for lot in charge_train:
            x, y = lot[0].to(device, non_blocking=True), lot[-1].to(device, non_blocking=True)
            haute = lot[1].to(device, non_blocking=True) if professeur is not None else None
            autre, part = None, 1.0
            if args.mixup:
                # Mélange de chaque image avec une autre du lot ; l'entrée reste sur la grille de 7 bits
                part = float(np.random.beta(args.mixup, args.mixup))
                ordre = torch.randperm(len(y), device=device)
                x, autre = torch.round((part * x + (1.0 - part) * x[ordre]) * 127.0) / 127.0, y[ordre]
                if haute is not None:
                    haute = part * haute + (1.0 - part) * haute[ordre]
            x = x.to(memory_format=torch.channels_last)
            optimiseur.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sortie_eleve = modele(x).flatten(1)
                valeur = perte(sortie_eleve, y)
                if autre is not None:
                    valeur = part * valeur + (1.0 - part) * perte(sortie_eleve, autre)
                if professeur is not None:
                    with torch.no_grad():
                        cible = professeur(haute.to(memory_format=torch.channels_last)).flatten(1).float()
                    t = args.kd_temperature
                    # Le professeur ne connaît que les espèces : distillation sur leurs logits, sans les échantillons
                    # « fond » (ni les mélanges qui en contiennent), qui n'ont que la perte d'étiquette
                    kl = F.kl_div(F.log_softmax(sortie_eleve.float()[:, :nb_especes] / t, dim=1), F.softmax(cible / t, dim=1),
                                  reduction="none").sum(1) * t * t
                    masque = (y < nb_especes).float()
                    if autre is not None:
                        masque = masque * (autre < nb_especes).float()
                    distillation = (kl * masque).sum() / masque.sum().clamp(min=1.0)
                    alpha = args.kd_alpha * masque.mean()
                    valeur = (1.0 - alpha) * valeur + alpha * distillation
            valeur.backward()
            optimiseur.step()
            planification.step()
            if moyenne_glissante is not None:
                moyenne_glissante.update_parameters(modele)
            cumul, vus = cumul + valeur.item() * len(y), vus + len(y)
        evalue = moyenne_glissante.module if moyenne_glissante is not None else modele
        top1, moyenne, _ = precisions(evaluer(evalue, charge_val, len(especes), device))
        historique.append({"epoque": epoque, "perte": round(cumul / vus, 4), "val_top1": round(top1, 4),
                           "val_moyenne_par_classe": round(moyenne, 4)})
        if moyenne > meilleur["moyenne_par_classe"]:
            meilleur = {"epoque": epoque, "top1": top1, "moyenne_par_classe": moyenne}
            torch.save(evalue.state_dict(), sortie / "best.pt")
        if epoque % 5 == 0 or epoque == epoques:
            print(f"  époque {epoque:3d}/{epoques} perte {cumul / vus:.3f} val top-1 {100 * top1:.1f} % "
                  f"(meilleure moyenne par classe {100 * meilleur['moyenne_par_classe']:.1f} %, époque {meilleur['epoque']})",
                  flush=True)

    # Test : une seule lecture, avec le modèle retenu sur la validation
    modele.load_state_dict(torch.load(sortie / "best.pt"))
    confusion = evaluer(modele, charge_test, len(especes), device)
    top1, moyenne, par_classe = precisions(confusion)

    rapport, justes = None, None
    if not args.professeur:
        rapport = exporter_onnx(modele, taille, sortie / "model.onnx", cfg["onnx_opset"])
        # Même test avec l'ONNX, en flottant 32 bits sur le CPU : la référence de la précision int8
        import onnxruntime

        session = onnxruntime.InferenceSession(str(sortie / "model.onnx"), providers=["CPUExecutionProvider"])
        justes = sum(int(session.run(None, {"input": classifier_crop_input(c, b, taille, cfg["crop_margin"])})[0]
                         .argmax() == k) for c, b, k in ensembles["test"])

    (sortie / "classes.json").write_text(json.dumps(especes, ensure_ascii=False), encoding="utf-8")
    mesures = {
        "nom": nom, "jeu": cfg["dataset"]["name"], "liste": liste, "architecture": architecture, "taille": taille,
        "graine": args.seed, "epoques": epoques, "score_min": args.score_min, "effectifs": effectifs,
        "professeur": bool(args.professeur), "lr": args.lr or reglages["lr"], "ema": args.ema, "mixup": args.mixup, "terrain": args.terrain,
        "distillation": ({"professeur": args.distiller, "alpha": args.kd_alpha, "temperature": args.kd_temperature}
                         if args.distiller else None),
        "validation": {k: round(v, 4) if isinstance(v, float) else v for k, v in meilleur.items()},
        "test": {"top1": round(top1, 4), "moyenne_par_classe": round(moyenne, 4),
                 "par_classe": dict(zip(especes, (round(v, 4) for v in par_classe))),
                 "confusion": confusion.tolist(),
                 "top1_onnx": None if justes is None else round(justes / len(ensembles["test"]), 4)},
        "onnx": rapport, "duree_s": round(time.time() - debut), "torch": torch.__version__,
        "historique": historique,
    }
    (sortie / "metrics.json").write_text(json.dumps(mesures, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"nom": nom, "validation": mesures["validation"], "test": {k: mesures["test"][k] for k in
                      ("top1", "moyenne_par_classe", "par_classe", "top1_onnx")}, "duree_s": mesures["duree_s"]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
