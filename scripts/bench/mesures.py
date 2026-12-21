"""Journal des mesures : chaque chiffre obtenu (carte ou PC) devient un fichier rattaché à sa branche et à son commit.

Les fichiers vont dans ``artifacts/mesures/`` : toutes les mesures s'écrivent
au même endroit, et ``TABLEAU.md``, régénéré à chaque ajout, permet de comparer une branche à la référence.

    python scripts/bench/mesures.py ajouter --sujet detecteur-416 --etiquette MESURÉ \\
        --titre "détecteur 416 px, SiLU en table" --m detecteur_ms=59.0 --m arene_o=1217184 --m img_s=8.0 \\
        --p taille=416 --p options="--cls-range 16 --silu-table --rescale-maxpool" \\
        --commande "python scripts/board/replay_chain.py …" --journal artifacts/replay/2026-12-15-416.json
    python scripts/bench/mesures.py tableau            # régénère TABLEAU.md
    python scripts/bench/mesures.py lister --sujet detecteur-416

Étiquettes : MESURÉ = sur la carte ; PC = mesuré sur PC (référence TOSA, flottant, onnxruntime) ;
SIMULÉ = Vela ou simulateur ; POSÉ = hypothèse. Une mesure sans commande rejouable n'est pas acceptée.
Avec MESURÉ, l'état de la carte (firmware flashé, ``scripts/board/carte.py statut``) est joint automatiquement.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from mountain import carte, paths

DOSSIER = paths.ARTIFACTS / "mesures"
ETIQUETTES = ("MESURÉ", "PC", "SIMULÉ", "POSÉ")


def _valeur(texte: str):
    try:
        v = float(texte.replace(",", "."))
        return int(v) if v.is_integer() and "." not in texte and "," not in texte else v
    except ValueError:
        return texte


def _paires(liste: list[str] | None) -> dict:
    out = {}
    for item in liste or []:
        if "=" not in item:
            sys.exit(f"attendu nom=valeur : {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = _valeur(v.strip())
    return out


def charger(sujet: str | None = None) -> list[dict]:
    out = []
    for f in sorted(DOSSIER.glob("*.json")):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if sujet is None or m.get("sujet") == sujet:
            m["_fichier"] = f.name
            out.append(m)
    return out


def ecrire_nouveau(dossier: Path, base: str, m: dict) -> Path:
    """Écrit ``<base>.json`` sans jamais écraser un fichier existant : ``-2``, ``-3``… en cas de collision.

    Création exclusive (mode ``x``) : deux écritures dans la même seconde ne peuvent plus se perdre.
    """
    n = 1
    while True:
        nom = f"{base}.json" if n == 1 else f"{base}-{n}.json"
        f = dossier / nom
        try:
            with open(f, "x", encoding="utf-8") as fh:
                fh.write(json.dumps(m, ensure_ascii=False, indent=2))
            return f
        except FileExistsError:
            n += 1


def ajouter(args) -> int:
    etiquette = args.etiquette.upper().replace("MESURE", "MESURÉ").replace("SIMULE", "SIMULÉ").replace("POSE", "POSÉ")
    if etiquette not in ETIQUETTES:
        sys.exit(f"étiquette parmi {', '.join(ETIQUETTES)}")
    if not args.commande and etiquette != "POSÉ":
        sys.exit("--commande obligatoire : une mesure sans commande rejouable n'a pas sa place ici")
    metriques = _paires(args.m)
    if not metriques:
        sys.exit("au moins une métrique : --m nom=valeur")
    m = {"quand": time.strftime("%Y-%m-%dT%H:%M:%S"), "sujet": args.sujet, "titre": args.titre or args.sujet,
         "etiquette": etiquette, "qui": args.qui or carte.qui_par_defaut(), **carte.git_info(),
         "parametres": _paires(args.p), "metriques": metriques, "commande": args.commande or "",
         "journal": args.journal or "", "note": args.note or "", "source": args.source or ""}
    if etiquette == "MESURÉ":
        etat = carte.lire_etat()
        m["firmware"] = {k: etat.get(k) for k in ("quand", "branche", "commit", "note", "images")} if etat else None
    DOSSIER.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9-]+", "-", args.sujet.lower()).strip("-")[:40]
    f = ecrire_nouveau(DOSSIER, f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}", m)
    tableau()
    print(f"mesure enregistrée : {f}")
    return 0


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}".replace(".", ",")
    return str(v).replace("|", "\\|")


def tableau(_args=None) -> int:
    mesures = charger()
    lignes = ["# Mesures du projet", "",
              "Généré par `scripts/bench/mesures.py tableau` — ne pas éditer. Une section par sujet, la plus récente "
              "en bas. Étiquettes : MESURÉ (carte), PC, SIMULÉ (Vela, simulateur), POSÉ.", ""]
    sujets: dict[str, list[dict]] = {}
    for m in mesures:
        sujets.setdefault(m["sujet"], []).append(m)
    for sujet, ms in sorted(sujets.items(), key=lambda kv: kv[1][-1]["quand"], reverse=True):
        noms = []
        for m in ms:
            noms += [k for k in m["metriques"] if k not in noms]
        lignes += [f"## {sujet}", "",
                   "| quand | étiquette | branche@commit | qui | titre | " + " | ".join(noms) + " |",
                   "|---|---|---|---|---|" + "---|" * len(noms)]
        for m in ms:
            branche = f"{m.get('branche', '')}@{m.get('commit', '')}{'*' if m.get('modifie') else ''}"
            lignes.append(f"| {m['quand'][:16].replace('T', ' ')} | {m['etiquette']} | {branche} | {m.get('qui', '')} "
                          f"| {_fmt(m.get('titre', ''))} | " + " | ".join(_fmt(m['metriques'].get(k, '')) for k in noms)
                          + " |")
        lignes.append("")
    DOSSIER.mkdir(parents=True, exist_ok=True)
    (DOSSIER / "TABLEAU.md").write_text("\n".join(lignes), encoding="utf-8")
    return 0


def lister(args) -> int:
    for m in charger(args.sujet):
        print(f"{m['quand']}  {m['etiquette']:<7} {m['sujet']:<28} {m.get('branche', '')}@{m.get('commit', '')}  "
              + "  ".join(f"{k}={_fmt(v)}" for k, v in m["metriques"].items()))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="action", required=True)
    a = sp.add_parser("ajouter")
    a.add_argument("--sujet", required=True, help="identifiant court et stable (ex. chaine-416, he-classifieur)")
    a.add_argument("--etiquette", required=True, help=" | ".join(ETIQUETTES))
    a.add_argument("--titre"), a.add_argument("--qui"), a.add_argument("--note")
    a.add_argument("--m", action="append", metavar="NOM=VALEUR", help="métrique (répétable)")
    a.add_argument("--p", action="append", metavar="NOM=VALEUR", help="paramètre de l'essai (répétable)")
    a.add_argument("--commande", help="commande exacte qui rejoue la mesure")
    a.add_argument("--journal", help="fichier de sortie détaillé (sous artifacts/)")
    a.add_argument("--source", help="pour une valeur reprise : note ou document d'origine")
    a.set_defaults(f=ajouter)
    sp.add_parser("tableau").set_defaults(f=tableau)
    l = sp.add_parser("lister")
    l.add_argument("--sujet")
    l.set_defaults(f=lister)
    args = ap.parse_args()
    return args.f(args)


if __name__ == "__main__":
    sys.exit(main())
