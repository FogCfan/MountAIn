"""La carte partagée : statut, verrou, exécution sous verrou et flash de la MRAM.

Une seule carte pour tous les utilisateurs et processus : **toute** opération qui parle à la carte passe par le
verrou de ``mountain.carte``. Les scripts J-Link du dépôt (``replay_chain.py``, ``selftest_chain.py``,
``probe_npu.py``) le prennent d'eux-mêmes ; pour le reste, ``executer`` l'enveloppe.

    python scripts/board/carte.py statut                      # qui tient la carte, ce qui est flashé
    python scripts/board/carte.py executer -- <commande …>    # une commande sous verrou
    python scripts/board/carte.py flasher --hp build/x/pipeline_runner.mram.bin
    python scripts/board/carte.py flasher --hp hp.mram.bin --he he.mram.bin@0x80300000   # deux images, une TOC
    python scripts/board/carte.py liberer --force             # retirer un verrou (geste humain, après vérification)

Flash : seuls ``app-gen-toc`` et ``app-write-mram -p`` de SETOOLS sont appelés (comme ``tools/flash_mram.sh`` du
SDK, dont ce script reprend la configuration de la TOC). Jamais ``updateSystemPackage``, ni effacement, ni OTP,
ni clés : ces opérations restent des gestes humains. Les cavaliers
J15 doivent être sur SEUART pendant le flash.

Variables : ``SETOOLS`` (ou ``ALIF_SETOOLS_ROOT``), ``ALIF_SEUART_PORT`` (port série du Secure Enclave, ex.
``COM5`` sous Windows), ``SE_BAUD`` (55 000 par défaut). Voir ``scripts/board/env.sh``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from mountain import carte

ADRESSE_DEFAUT = 0x80008000  # __ROM_BASE des scripts d'édition de liens du SDK
MRAM_FIN = 0x80000000 + int(4.46 * 1024 * 1024)


def _setools() -> Path:
    d = os.environ.get("SETOOLS") or os.environ.get("ALIF_SETOOLS_ROOT")
    if not d:
        sys.exit("SETOOLS n'est pas défini (source scripts/board/env.sh, ou scripts/board/env.local.sh)")
    p = Path(d)
    exe = ".exe" if os.name == "nt" else ""
    for outil in ("app-gen-toc", "app-write-mram"):
        if not (p / f"{outil}{exe}").exists():
            sys.exit(f"{outil}{exe} introuvable dans SETOOLS = {p}")
    return p


def _image(spec: str, defaut: int) -> tuple[Path, int]:
    """« fichier[@0xADRESSE] » → (chemin, adresse)."""
    m = re.fullmatch(r"(.+?)(?:@(0x[0-9A-Fa-f]+))?", spec)
    chemin, adresse = Path(m.group(1)), int(m.group(2), 16) if m.group(2) else defaut
    if not chemin.is_file():
        sys.exit(f"image introuvable : {chemin}")
    if not (0x80000000 <= adresse < MRAM_FIN):
        sys.exit(f"adresse hors de la MRAM applicative : 0x{adresse:08X}")
    return chemin, adresse


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def cmd_statut(_args) -> int:
    v = carte.lire_verrou()
    print("Verrou :", carte.decrire(v) if v else "libre")
    etat = carte.lire_etat()
    if etat:
        print("Flashé :", time.strftime("%Y-%m-%d %H:%M", time.localtime(etat.get("quand", 0))),
              "par", etat.get("qui", "?"), "—", etat.get("branche", "?"), etat.get("commit", ""),
              "(modifié)" if etat.get("modifie") else "")
        for img in etat.get("images", []):
            print(f"  {img['coeur']}: {img['fichier']} @ {img['adresse']} ({img['octets']} o, {img['sha']})")
        if etat.get("note"):
            print("  note :", etat["note"])
    else:
        print("Flashé : inconnu (aucun flash enregistré par ce script)")
    print("J-Link :", carte.jlink_exe())
    return 0


def cmd_executer(args) -> int:
    if not args.commande:
        sys.exit("usage : carte.py executer -- <commande …>")
    commande = args.commande[1:] if args.commande[0] == "--" else args.commande
    with carte.verrou(args.quoi or " ".join(commande)[:200], qui=args.qui, attente=args.attendre):
        return subprocess.call(commande)


def cmd_flasher(args) -> int:
    if not args.hp and not args.he:
        sys.exit("donner --hp et/ou --he")
    setools = _setools()
    images = []
    if args.hp:
        images.append(("HP", *_image(args.hp, ADRESSE_DEFAUT)))
    if args.he:
        images.append(("HE", *_image(args.he, ADRESSE_DEFAUT)))
    # Deux images : elles ne doivent pas se recouvrir (le SDK lie HP et HE à la même adresse par défaut).
    if len(images) == 2:
        (_, a, aa), (_, b, ab) = images
        if not (aa + a.stat().st_size <= ab or ab + b.stat().st_size <= aa):
            sys.exit(f"les images HP (0x{aa:08X}, {a.stat().st_size} o) et HE (0x{ab:08X}, {b.stat().st_size} o) "
                     "se recouvrent : lier l'image HE à une autre adresse MRAM")
    # Si les deux ELF (.axf à côté des .bin) sont là : sections mémoire disjointes (dual_mem_check.py).
    if len(images) == 2:
        axf = [p.with_name(p.name.split(".")[0] + ".axf") for _, p, _ in images]
        if all(x.exists() for x in axf):
            import dual_mem_check
            erreurs = dual_mem_check.verifier(dual_mem_check.lire_elf(axf[0]), dual_mem_check.lire_elf(axf[1]),
                                              (dual_mem_check.MRAM_DEBUT, MRAM_FIN))
            if erreurs:
                sys.exit("contrôle HP/HE refusé :\n  " + "\n  ".join(erreurs))
    port = args.port or os.environ.get("ALIF_SEUART_PORT", "")
    if not port:
        sys.exit("port du Secure Enclave inconnu : --port COMx ou ALIF_SEUART_PORT")
    baud = str(args.baud or os.environ.get("SE_BAUD", "55000"))
    nom = args.nom or re.sub(r"[^A-Za-z0-9_]+", "_", images[0][1].name.split(".")[0])[:40]

    cfg = {"DEVICE": {"disabled": True, "binary": "app-device-config.json", "version": "0.5.00", "signed": True}}
    for coeur, chemin, adresse in images:
        fichier = f"{nom}_{coeur.lower()}.bin"
        shutil.copyfile(chemin, setools / "build" / "images" / fichier)
        cfg[f"{coeur}_APP"] = {"disabled": False, "binary": fichier, "version": "1.0.0", "signed": False,
                               "cpu_id": f"M55_{coeur}", "mramAddress": f"0x{adresse:08X}", "flags": ["boot"]}
    (setools / "build" / "config" / f"{nom}.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")

    isp = setools / "isp_config_data.cfg"
    if isp.exists():
        texte = isp.read_text(encoding="utf-8", errors="replace")
        nouveau = re.sub(r"(?m)^comport .*$", f"comport {port}", texte)
        if nouveau != texte:
            isp.write_text(nouveau, encoding="utf-8")

    exe = ".exe" if os.name == "nt" else ""
    resume = ", ".join(f"{c} {p.name} @ 0x{a:08X}" for c, p, a in images)
    with carte.verrou(f"flash MRAM : {resume}", qui=args.qui, attente=args.attendre):
        print(f"== TOC {nom} : {resume}", flush=True)
        r = subprocess.run([str(setools / f"app-gen-toc{exe}"), "-f", f"build/config/{nom}.json"], cwd=setools)
        if r.returncode:
            return r.returncode
        print(f"== écriture de la MRAM ({port}, {baud} bauds) — si l'outil attend le SE, appuyer sur RESET",
              flush=True)
        debut = time.time()
        r = subprocess.run([str(setools / f"app-write-mram{exe}"), "-p", "-b", baud, "-c", port], cwd=setools)
        if r.returncode:
            print("ÉCHEC du flash : cavaliers J15 sur SEUART ? port juste ? carte sur PRG USB ?", file=sys.stderr)
            return r.returncode
        etat = {"quand": time.time(), "qui": args.qui or carte.qui_par_defaut(), **carte.git_info(),
                "duree_s": round(time.time() - debut), "note": args.note or "",
                "images": [{"coeur": c, "fichier": str(p), "adresse": f"0x{a:08X}", "octets": p.stat().st_size,
                            "sha": _sha(p)} for c, p, a in images]}
        carte.ecrire_etat(etat)
        print(f"== flash terminé en {etat['duree_s']} s")
    return 0


def cmd_liberer(args) -> int:
    if not args.force:
        sys.exit("retirer le verrou d'un autre est un geste humain : ajouter --force après avoir vérifié")
    v = carte.liberer_force()
    print("verrou retiré :", carte.decrire(v) if v else "(il n'y en avait pas)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="action", required=True)
    sp.add_parser("statut", help="détenteur du verrou et firmware flashé").set_defaults(f=cmd_statut)

    e = sp.add_parser("executer", help="exécuter une commande sous le verrou de la carte")
    e.add_argument("--qui"), e.add_argument("--quoi"), e.add_argument("--attendre", type=float)
    e.add_argument("commande", nargs=argparse.REMAINDER)
    e.set_defaults(f=cmd_executer)

    f = sp.add_parser("flasher", help="écrire une ou deux images dans la MRAM (une TOC)")
    f.add_argument("--hp", help="image du cœur HP : fichier[@0xADRESSE] (défaut 0x80008000)")
    f.add_argument("--he", help="image du cœur HE : fichier[@0xADRESSE]")
    f.add_argument("--port"), f.add_argument("--baud", type=int), f.add_argument("--nom")
    f.add_argument("--qui"), f.add_argument("--attendre", type=float)
    f.add_argument("--note", help="ce que contient ce firmware (options CMake, modèles), gardé dans l'état")
    f.set_defaults(f=cmd_flasher)

    lb = sp.add_parser("liberer", help="retirer le verrou (humain)")
    lb.add_argument("--force", action="store_true")
    lb.set_defaults(f=cmd_liberer)

    args = ap.parse_args()
    try:
        return args.f(args)
    except carte.CarteOccupee as e:
        print(f"[carte] {e}\nRéessayer plus tard, ou avancer sur autre chose en attendant.", file=sys.stderr)
        return 75


if __name__ == "__main__":
    sys.exit(main())
