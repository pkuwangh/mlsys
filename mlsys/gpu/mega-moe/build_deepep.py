#!/usr/bin/env python3
"""Build DeepEP v2's host extension with the base environment's C++20 compiler."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from deepep_runtime import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    configure()
    os.environ["MAX_JOBS"] = str(args.jobs)
    # The conda compiler uses its own sysroot. Expose only elfutils headers,
    # not all of /usr/include (which would mix host and sysroot libc headers).
    headers = Path(sys.prefix) / "build-include"
    headers.mkdir(exist_ok=True)
    shutil.copytree("/usr/include/elfutils", headers / "elfutils", dirs_exist_ok=True)
    for name in ("gelf.h", "libelf.h", "dwarf.h"):
        shutil.copy2(Path("/usr/include") / name, headers / name)
    os.environ["CPATH"] = str(headers) + os.pathsep + os.environ.get("CPATH", "")
    source = Path(__file__).resolve().parent.parent / "backends/DeepEP-v2"
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=source, check=True)


if __name__ == "__main__":
    main()
