#!/usr/bin/env python3
"""Collect a warmed-up four-GPU MoE Nsight Systems trace and GPU metrics."""

import argparse
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

NSYS = "/home/scratch.svc_compute_arch/release/nsightSystems/linux-x86_64/rel/2026.6.1.137/bin/nsys"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Query profiler and GPU metric support")
    parser.add_argument("--backend", choices=("cutemok", "dist_moe", "hybridep", "nccl_ep", "deepep"))
    parser.add_argument("--cpu-sync", action="store_true", help="HybridEP CPU-count variant")
    parser.add_argument("--shape", choices=("original", "qwen235b"), default="original")
    parser.add_argument("--cuda-graph-pair", action="store_true")
    parser.add_argument("--expert-impl", choices=("te", "torch"), default="te", help="NCCL EP expert path")
    parser.add_argument("--compile-experts", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.check:
        report = {}
        for key, command in {
            "version": [NSYS, "--version"],
            "devices": [NSYS, "profile", "--gpu-metrics-devices=help"],
            "metric_sets": [NSYS, "profile", "--gpu-metrics-set=help"],
        }.items():
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            report[key] = {"exit_code": result.returncode, "output": result.stdout}
            print(key, result.stdout, flush=True)
        (output / "profiler-support.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    if not args.backend:
        parser.error("--backend is required unless --check is set")
    if args.cpu_sync and args.backend != "hybridep":
        parser.error("This comparison profiles CPU sync only for HybridEP")
    if args.cpu_sync and args.cuda_graph_pair:
        parser.error("CPU count readback requires eager execution")
    if args.expert_impl == "torch" and args.backend != "nccl_ep":
        parser.error("--expert-impl torch is supported for NCCL EP")
    if args.compile_experts and args.expert_impl != "torch":
        parser.error("--compile-experts requires --expert-impl torch")
    root = Path(__file__).resolve().parent
    env_name, backend_env = {
        "cutemok": ("dist-moe", "default"),
        "dist_moe": ("dist-moe", "default"),
        "hybridep": ("hybridep", "hybridep"),
        "nccl_ep": ("nccl-ep", "nccl_ep"),
        "deepep": ("deepep", "deepep"),
    }[args.backend]
    python = root / (".venv-" + env_name) / "bin/python"
    name = args.backend + ("-cpu-sync" if args.cpu_sync else "-gpu-counts")
    if args.expert_impl == "torch":
        name += "-torch"
    if args.cuda_graph_pair:
        name += "-graph"
    base = output / name
    if base.with_suffix(".nsys-rep").exists():
        parser.error("Report already exists; choose a new --output-dir")
    command = [
        NSYS,
        "profile",
        "--trace=cuda,nvtx,osrt",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-graph-trace=node:nvtx-precapture",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=none",
        "--gpu-metrics-devices=cuda-visible",
        "--gpu-metrics-frequency=10000",
        "--gpu-metrics-set=gb11x",
        "--output=" + str(base),
        "--",
        str(python),
        str(root / "run_distributed.py"),
        "--backend-env",
        backend_env,
        "--nproc",
        "4",
        "--timeout-seconds",
        "1200",
        "bench_" + args.backend + ".py",
        "--profile",
        "--tokens",
        "8192",
        "--warmup",
        str(args.warmup),
        "--iterations",
        str(args.iterations),
        "--output",
        str(base) + ".json",
    ]
    if args.backend == "cutemok":
        command.append("--no-shared-expert")
    if args.cpu_sync:
        command.append("--cpu-sync")
    if args.shape == "qwen235b":
        command += [
            "--hidden",
            "4096",
            "--intermediate",
            "1536",
            "--experts",
            "128",
            "--topk",
            "8",
            "--routing",
            "balanced",
        ]
    if args.cuda_graph_pair:
        command.append("--cuda-graph-pair")
    if args.backend == "nccl_ep":
        command += ["--expert-impl", args.expert_impl]
    if args.compile_experts:
        command.append("--compile-experts")
    env = os.environ.copy()
    print(shlex.join(command), flush=True)
    (output / (name + "-command.json")).write_text(json.dumps(command, indent=2) + "\n")
    # Keep collection buffers and compiler temporaries off the shared filesystem.
    with tempfile.TemporaryDirectory(prefix="moe-nsys-", dir="/tmp") as temp:
        env["TMPDIR"] = temp
        env["NSYS_TMPDIR"] = temp
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
