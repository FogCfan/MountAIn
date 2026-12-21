#!/usr/bin/env python3
"""Banc carte : une commande de l'export NPU à la mesure enregistrée (REQ-028).

Enchaîne : sources C++ des exports (gen_model.py), référence TOSA en cache, compilation de
``cpp/pipeline_runner`` (toujours avec -DPIPELINE_SELFTEST_IMAGE, sinon ``run_chain`` est inliné et le rejeu ne le
trouve plus), flash par ``carte.py flasher``, rejeu J-Link, comparaison image par image avec la référence TOSA,
puis ``mesures.py ajouter`` (étiquette MESURÉ).

    source scripts/board/env.sh
    python scripts/bench/banc_carte.py --hp-export exports/npu/<détecteur> --cls-export exports/npu/<classifieur> \\
        --par-espece 20 --sujet banc-416 --titre "…" [--jobs 12] [--sans-flash] [--sans-mesure]

Les chemins relatifs se résolvent depuis le dossier courant, sinon depuis la racine du dépôt
(exports, modèles et jeux de données sont sous la racine du dépôt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from mountain import paths

RACINE = paths.ROOT
PY = sys.executable


def resoudre(p: str | Path) -> Path:
    p = Path(p)
    if p.is_absolute() or p.exists():
        return p.resolve()
    s = paths.SHARED_ROOT / p
    if s.exists():
        return s.resolve()
    sys.exit(f"introuvable : {p} (ni ici, ni sous {paths.SHARED_ROOT})")


def lancer(cmd: list, **kw) -> subprocess.CompletedProcess:
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=RACINE, **kw)
    if r.returncode:
        sys.exit(f"échec ({r.returncode}) : {cmd[0]} {cmd[1] if len(cmd) > 1 else ''}")
    return r


def empreinte(d: Path) -> str:
    return hashlib.sha1((d / "model.tosa").read_bytes()).hexdigest()[:8]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hp-export", required=True, help="export du détecteur (--target hp)")
    ap.add_argument("--cls-export", required=True, help="export du classifieur (--target hp)")
    ap.add_argument("--dataset", default="data/datasets/inat/faune")
    ap.add_argument("--par-espece", type=int, help="images par espèce (défaut : toutes)")
    ap.add_argument("--sujet", default="banc-carte")
    ap.add_argument("--titre")
    ap.add_argument("--etiquette", default="MESURÉ")
    ap.add_argument("--build", default="build/pipeline_runner_416_hp", help="dossier de build (dans le dépôt)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 4), help="processus de la référence TOSA")
    ap.add_argument("--options", nargs="*", default=["-DPIPELINE_FLIP=ON", "-DPIPELINE_VOTE=ON", "-DVOTE_MIN_MARGIN=8"],
                    help="options CMake du firmware")
    ap.add_argument("--sans-flash", action="store_true", help="ne flashe pas (firmware déjà sur la carte)")
    ap.add_argument("--sans-mesure", action="store_true", help="n'enregistre rien")
    a = ap.parse_args()

    det, cls, dataset = resoudre(a.hp_export), resoudre(a.cls_export), resoudre(a.dataset)
    build = RACINE / a.build
    n = a.par_espece or 0
    cle = f"{det.name}-{empreinte(det)}__{cls.name}-{empreinte(cls)}__n{n}"
    banc = paths.ARTIFACTS / "banc" / cle
    banc.mkdir(parents=True, exist_ok=True)
    cache = paths.ARTIFACTS / "cache_tosa"   # sorties du modèle de référence, partagées entre les passages

    # 1. sources C++ des deux exports
    gen = RACINE / "external/organisateur/alif_aidge_sdk/alif_aidge_sdk/gen_model.py"
    if not gen.exists():
        gen = paths.SHARED_ROOT / "external/organisateur/alif_aidge_sdk/alif_aidge_sdk/gen_model.py"
    for e in (det, cls):
        if not (e / "generated" / "model_data.cc").exists():
            lancer([PY, gen, "--export-dir", e, "--out", e / "generated"])

    # 2. référence TOSA (en cache si elle existe pour ces exports et ces images) + image d'essai du firmware
    chaine, selftest = banc / "chain.json", banc / "selftest"
    if chaine.exists() and list(selftest.glob("selftest_*.rgb")):
        print(f"référence TOSA en cache : {chaine}")
    else:
        cmd = [PY, "scripts/npu/sdk_eval_chain.py", "--detector", det, "--classifier", cls, "--dataset", dataset,
               "--miroir", "--jobs", a.jobs, "--cache-dir", cache, "--selftest-dir", selftest, "--out", chaine]
        if n:
            cmd += ["--max-per-class", n]
        lancer(cmd)
    image_essai = next(selftest.glob("selftest_*.rgb"))

    # 3. compilation (l'image d'essai est toujours embarquée)
    lancer(["cmake", "-S", "cpp/pipeline_runner", "-B", build, "-DALIF_SUBSYSTEM=HP", "-DTARGET_BOARD=AppKit-e7",
            "-DALIF_CAMERA_MODULE=MT9M114", f"-DMODEL_DIR={det / 'generated'}",
            f"-DCLASSIFIER_MODEL_DIR={cls / 'generated'}", f"-DPIPELINE_SELFTEST_IMAGE={image_essai}", *a.options],
           stdout=subprocess.DEVNULL)
    lancer(["cmake", "--build", build, "-j8"], stdout=subprocess.DEVNULL)
    mram = build / "pipeline_runner.mram.bin"

    # 4-5. flash (sous verrou, par carte.py), rejeu et comparaison image par image. La carte est partagée : si un
    # autre agent flashe entre notre flash et la fin du rejeu, la mesure ne vaut rien, on recommence.
    from mountain import carte as _carte
    os.environ.setdefault("MOUNTAIN_CARTE_ATTENTE", "1800")
    sha = hashlib.sha256(mram.read_bytes()).hexdigest()[:16]

    def hp_flashe() -> str | None:
        return next((i["sha"] for i in _carte.lire_etat().get("images", []) if i["coeur"] == "HP"), None)

    rejeu = banc / "replay.json"
    cmd = [PY, "scripts/board/replay_chain.py", "--build", build, "--dataset", dataset, "--detector", det,
           "--classifier", cls, "--reference", chaine, "--out", rejeu]
    if n:
        cmd += ["--max-per-class", n]
    for essai in range(4):
        if not a.sans_flash:
            lancer([PY, "scripts/board/carte.py", "flasher", "--hp", mram, "--note", f"banc_carte {a.sujet}"],
                   stdout=subprocess.DEVNULL)
        lancer(cmd, stdout=subprocess.DEVNULL)
        if a.sans_flash or hp_flashe() == sha:
            break
        print("un autre firmware a été flashé pendant le rejeu : on recommence", flush=True)
    else:
        sys.exit("la carte change de firmware sous nos pieds : mesure abandonnée")
    r = json.loads(rejeu.read_text(encoding="utf-8"))
    ref, t, tous = r["contre_reference"], r["temps_ms"], r["bilan"]["toutes"]
    identique = (ref["images_aux_octets_differents"] == 0 and ref["retrouve_par_la_carte_seule"] == 0
                 and ref["retrouve_par_la_reference_seule"] == 0
                 and ref["meme_nombre_de_detections"] == ref["images_comparees"]
                 and ref["meme_espece_si_retrouve_par_les_deux"] == ref["retrouve_par_les_deux"])
    # Cadence de calcul : détecteur + décodage + par animal recadrage et classifieur ; hors caméra et affichage.
    ms = t["detecteur"] + t["decodage"] + r["animaux_detectes_par_image"] * (t["recadrage_par_imagette"]
                                                                            + t["classifieur_par_imagette"])
    img_s = round(1000.0 / ms, 2)
    m = {"images": tous["images"], "chaine_complete": tous["chaine_complete"], "animal_retrouve": tous["animal_retrouve"],
         "espece_juste_si_retrouve": tous["espece_juste_si_retrouve"], "carte_identique_a_tosa": int(identique),
         "images_comparees": ref["images_comparees"], "chaine_tosa": ref["chaine_reference"],
         "chaine_carte": ref["chaine_carte"], "detecteur_ms": t["detecteur"],
         "classifieur_ms_par_imagette": t["classifieur_par_imagette"], "img_s_calcul_estime": img_s}
    print(json.dumps({**m, "rejeu": str(rejeu)}, ensure_ascii=False, indent=1))

    # 6. enregistrement
    if not a.sans_mesure:
        cmd_rejouable = " ".join(["python scripts/bench/banc_carte.py", f"--hp-export {a.hp_export}",
                                  f"--cls-export {a.cls_export}"] + ([f"--par-espece {n}"] if n else []))
        lancer([PY, "scripts/bench/mesures.py", "ajouter", "--sujet", a.sujet, "--etiquette", a.etiquette,
                "--titre", a.titre or f"banc carte {det.name} + {cls.name}", "--commande", cmd_rejouable,
                "--journal", rejeu.relative_to(paths.ARTIFACTS) if paths.ARTIFACTS in rejeu.parents else rejeu,
                *[x for k, v in m.items() for x in ("--m", f"{k}={v}")]])
    return 0 if identique else 2


if __name__ == "__main__":
    sys.exit(main())
