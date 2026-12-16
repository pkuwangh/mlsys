#!/usr/bin/env python3
"""Build TE 2.19's PyTorch extension after installing its runtime wheels."""

import argparse
import os
import subprocess
import sys

from hybridep_runtime import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    configure()
    os.environ["MAX_JOBS"] = str(args.jobs)
    os.environ["NVTE_CUDA_ARCHS"] = "103"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-build-isolation",
            "transformer-engine-torch==2.19.0",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
