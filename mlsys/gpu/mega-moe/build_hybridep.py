#!/usr/bin/env python3
"""Build the pinned single-node HybridEP extensions with the environment's CUDA toolkit."""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-home", type=Path, default=Path(sys.base_prefix))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = root.parent / "backends/DeepEP-hybridep"
    cuda = args.cuda_home.resolve()
    target = cuda / "targets" / (platform.machine() + "-linux")
    site = cuda / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    libraries = site / "nvidia/cu13/lib"
    links = root / ".venv-hybridep/build-links"
    links.mkdir(parents=True, exist_ok=True)
    nvtx = links / "libnvtx3interop.so"
    if not nvtx.exists():
        nvtx.symlink_to(libraries / "libnvtx3interop.so.1")
    env = os.environ.copy()
    env.update(
        CUDA_HOME=str(cuda),
        TORCH_CUDA_ARCH_LIST="10.3",
        MAX_JOBS=str(args.jobs),
        HYBRID_EP_MULTINODE="0",
        CXX=str(cuda / "bin/g++"),
        CC=str(cuda / "bin/gcc"),
    )
    for name, entries in {
        "PATH": [cuda / "bin"],
        "CPATH": [target / "include", target / "include/cccl", site / "nvidia/cu13/include"],
        "LIBRARY_PATH": [links, target / "lib", target / "lib/stubs", libraries],
    }.items():
        env[name] = os.pathsep.join(map(str, entries)) + os.pathsep + env.get(name, "")
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=source, env=env, check=True)


if __name__ == "__main__":
    main()
