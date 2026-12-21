#!/usr/bin/env python3
"""Test hôte du double tampon RGB du HP (cpp/pipeline_dual/double_tampon.cpp) : 1 000 tours avec HAL et caméra
simulés ; alternance stricte des deux tampons, image du tour intacte sous le NPU, échecs de capture rattrapés.

Demande CMake et un compilateur C++ ; ni carte ni modèle.

    python tests/check_double_tampon_cpp.py
"""

import subprocess
import sys

from mountain import paths

SOURCE = paths.ROOT / "cpp" / "pipeline_dual" / "host_test_double_tampon"
BUILD = paths.ROOT / "build" / "host_double_tampon"


def main() -> int:
    for cmd in (["cmake", "-S", str(SOURCE), "-B", str(BUILD)], ["cmake", "--build", str(BUILD)]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print((r.stdout + r.stderr)[-3000:])
            return 1
    exe = next(p for p in (BUILD / "host_dt.exe", BUILD / "host_dt") if p.exists())
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    print(r.stdout.strip())
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
