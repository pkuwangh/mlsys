#!/usr/bin/env python3
"""Launch a sibling script with torchrun; usable as the script argument to run_gpu.py."""

import argparse
import os
import shlex
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--backend-env", choices=("default", "hybridep", "nccl_ep", "deepep"), default="default")
    parser.add_argument(
        "script",
        choices=(
            "check_comm.py",
            "check_cutemok.py",
            "check_imbalance.py",
            "bench_cutemok.py",
            "bench_dist_moe.py",
            "bench_hybridep.py",
            "bench_nccl_ep.py",
            "bench_deepep.py",
        ),
    )
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.backend_env == "hybridep":
        from hybridep_runtime import configure

        configure()
    if args.backend_env == "nccl_ep":
        from nccl_ep_runtime import configure

        configure()
    if args.backend_env == "deepep":
        from deepep_runtime import configure

        configure()
    if args.nproc < 1 or args.timeout_seconds < 1:
        parser.error("--nproc and --timeout-seconds must be positive")
    timeout = shutil.which("timeout")
    if timeout is None:
        raise RuntimeError("GNU timeout is required to bound the GPU job")
    script = Path(__file__).resolve().parent / args.script
    command = [
        timeout,
        "--kill-after=30s",
        str(args.timeout_seconds),
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={args.nproc}",
        str(script),
        *args.script_args,
    ]
    print(shlex.join(command), flush=True)
    os.execv(timeout, command)


if __name__ == "__main__":
    main()
