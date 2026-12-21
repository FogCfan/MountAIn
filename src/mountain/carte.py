"""La carte physique : une seule, partagée entre tous les utilisateurs et tous les processus.

Trois services, sans dépendance au-delà de la bibliothèque standard :

- **le verrou** : un seul processus à la fois parle à la carte (J-Link, SETOOLS, console). Deux sessions J-Link
  simultanées, ou un flash pendant un rejeu d'images, donnent des mesures fausses sans message d'erreur clair.
  Le verrou est un fichier ``artifacts/carte/verrou.json`` créé de façon exclusive ; il est
  réentrant pour les processus enfants (jeton ``MOUNTAIN_CARTE_JETON`` transmis par l'environnement) et repris
  automatiquement si son détenteur est mort ;
- **l'état** : ``artifacts/carte/etat.json`` dit ce qui est flashé (images, commit, empreinte) ; on évite
  ainsi un flash inutile, et on sait à quel firmware se rapporte une mesure ;
- **les exécutables** : J-Link Commander s'appelle ``JLink.exe`` sous Windows et ``JLinkExe`` ailleurs.

Le verrou vit sous la racine du dépôt (:data:`mountain.paths.ROOT`), donc tous les processus voient le même fichier.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Iterator

from . import paths

DOSSIER = paths.ARTIFACTS / "carte"
VERROU = DOSSIER / "verrou.json"
ETAT = DOSSIER / "etat.json"
JOURNAL = DOSSIER / "journal.log"
JETON_ENV = "MOUNTAIN_CARTE_JETON"
#: Attente maximale du verrou, en secondes (une commande interactive est parfois coupée au bout de quelques minutes).
ATTENTE_DEFAUT = float(os.environ.get("MOUNTAIN_CARTE_ATTENTE", "100"))


class CarteOccupee(RuntimeError):
    """Le verrou est tenu par un autre processus vivant."""


# ------------------------------------------------------------------ exécutables


def jlink_exe() -> str:
    """J-Link Commander : ``$JLINK_EXE``, sinon ``JLink.exe`` (Windows) ou ``JLinkExe``, cherché aussi dans
    ``$JLINK_ROOT``."""
    env = os.environ.get("JLINK_EXE")
    if env:
        return env
    nom = "JLink.exe" if os.name == "nt" else "JLinkExe"
    racine = os.environ.get("JLINK_ROOT")
    if racine and (Path(racine) / nom).exists():
        return str(Path(racine) / nom)
    return shutil.which(nom) or nom


# ------------------------------------------------------------------ processus vivant


def _pid_vivant(pid: int) -> bool:
    """Le processus ``pid`` existe-t-il encore ? (Sous Windows, ``os.kill(pid, 0)`` TUERAIT le processus.)"""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ------------------------------------------------------------------ verrou


def qui_par_defaut() -> str:
    """Nom du détenteur : ``$MOUNTAIN_QUI``, sinon « humain »."""
    return os.environ.get("MOUNTAIN_QUI") or "humain"


def lire_verrou() -> dict | None:
    try:
        return json.loads(VERROU.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _journal(texte: str) -> None:
    DOSSIER.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {texte}\n")


def decrire(v: dict) -> str:
    depuis = time.strftime("%H:%M:%S", time.localtime(v.get("depuis", 0)))
    duree = int(time.time() - v.get("depuis", time.time()))
    return f"{v.get('qui', '?')} (pid {v.get('pid')}, depuis {depuis}, {duree} s) : {v.get('quoi', '')}"


def _essayer(qui: str, quoi: str) -> dict | None:
    DOSSIER.mkdir(parents=True, exist_ok=True)
    v = {"qui": qui, "quoi": quoi, "pid": os.getpid(), "hote": socket.gethostname(), "depuis": time.time(),
         "jeton": uuid.uuid4().hex}
    try:
        fd = os.open(VERROU, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False)
    return v


@contextlib.contextmanager
def verrou(quoi: str, qui: str | None = None, attente: float | None = None) -> Iterator[dict]:
    """Prend le verrou de la carte le temps du bloc ``with``.

    Réentrant : si l'environnement porte le jeton du verrou en place (processus enfant d'un détenteur), rien n'est
    pris ni rendu. Un verrou dont le processus est mort est repris. Lève :class:`CarteOccupee` au-delà de
    ``attente`` secondes (``MOUNTAIN_CARTE_ATTENTE``, 100 par défaut).
    """
    qui = qui or qui_par_defaut()
    attente = ATTENTE_DEFAUT if attente is None else attente
    actuel = lire_verrou()
    if actuel and os.environ.get(JETON_ENV) and actuel.get("jeton") == os.environ.get(JETON_ENV):
        yield actuel
        return
    fin = time.monotonic() + attente
    annonce = 0.0
    while True:
        v = _essayer(qui, quoi)
        if v:
            break
        actuel = lire_verrou()
        if actuel is None:
            continue  # libéré entre-temps (ou en cours d'écriture) : on réessaie
        if actuel.get("hote") == socket.gethostname() and not _pid_vivant(int(actuel.get("pid", 0))):
            _journal(f"verrou repris : détenteur mort — {decrire(actuel)}")
            with contextlib.suppress(OSError):
                VERROU.unlink()
            continue
        if time.monotonic() >= fin:
            raise CarteOccupee(f"carte occupée par {decrire(actuel)}")
        if time.monotonic() >= annonce:
            print(f"[carte] occupée par {decrire(actuel)} — j'attends (au plus {int(fin - time.monotonic())} s)",
                  file=sys.stderr, flush=True)
            annonce = time.monotonic() + 30
        time.sleep(2)
    _journal(f"pris   par {qui} : {quoi}")
    ancien = os.environ.get(JETON_ENV)
    os.environ[JETON_ENV] = v["jeton"]
    try:
        yield v
    finally:
        if ancien is None:
            os.environ.pop(JETON_ENV, None)
        else:
            os.environ[JETON_ENV] = ancien
        if (lire_verrou() or {}).get("jeton") == v["jeton"]:
            with contextlib.suppress(OSError):
                VERROU.unlink()
        _journal(f"rendu  par {qui} ({int(time.time() - v['depuis'])} s)")


def liberer_force() -> dict | None:
    """Retire le verrou quel que soit son détenteur (geste humain, après vérification)."""
    v = lire_verrou()
    with contextlib.suppress(OSError):
        VERROU.unlink()
    if v:
        _journal(f"verrou retiré à la main — {decrire(v)}")
    return v


# ------------------------------------------------------------------ état de la carte


def lire_etat() -> dict:
    try:
        return json.loads(ETAT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def ecrire_etat(etat: dict) -> None:
    DOSSIER.mkdir(parents=True, exist_ok=True)
    tmp = ETAT.with_suffix(".tmp")
    tmp.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, ETAT)


def git_info(dossier: Path | None = None) -> dict:
    """Branche, commit et état (modifié ou non) du dépôt où l'on travaille."""
    d = str(dossier or paths.ROOT)

    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", d, *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""

    return {"branche": git("rev-parse", "--abbrev-ref", "HEAD"), "commit": git("rev-parse", "--short", "HEAD"),
            "modifie": bool(git("status", "--porcelain", "--untracked-files=no"))}


# ------------------------------------------------------------------ J-Link


def jlink(device: str, script: Path, *, quoi: str | None = None, speed: int = 4000) -> subprocess.CompletedProcess:
    """Exécute un script J-Link Commander sous le verrou de la carte."""
    cmd = [jlink_exe(), "-NoGui", "1", "-device", device, "-if", "SWD", "-speed", str(speed),
           "-autoconnect", "1", "-CommandFile", str(script)]
    with verrou(quoi or f"J-Link {device} {Path(script).name}"):
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace")
