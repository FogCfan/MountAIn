#!/usr/bin/env python3
"""Test hôte de la boîte aux lettres HP/HE (cpp/dual_mailbox/, cf. REQ-026) : deux fils d'exécution, 2 x 200 000
échanges (séquentiels puis en pipeline), contrôle des données, des compteurs et des délais bornés.

Lance aussi host_he_watch (R2, échéance de 300 ms) et host_he_resume (R2, reprise du HE).

Demande CMake et un compilateur C++ ; ni carte ni modèle.

    python tests/check_mailbox_cpp.py
"""

import subprocess
import sys

from mountain import paths

SOURCE = paths.ROOT / "cpp" / "dual_mailbox" / "host_test"
BUILD = paths.ROOT / "build" / "host_mailbox"


def main() -> int:
    for cmd in (["cmake", "-S", str(SOURCE), "-B", str(BUILD)], ["cmake", "--build", str(BUILD)]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print((r.stdout + r.stderr)[-3000:])
            return 1
    # host_mailbox (deux fils, long) puis les tests de logique pure : échéance du HE (he_watch) et reprise du HE (he_resume)
    code = 0
    for nom in ("host_mailbox", "host_he_watch", "host_he_resume"):
        exe = next(p for p in (BUILD / f"{nom}.exe", BUILD / nom) if p.exists())
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
        print((r.stdout + r.stderr).strip())
        code = code or r.returncode
    return code


if __name__ == "__main__":
    sys.exit(main())
