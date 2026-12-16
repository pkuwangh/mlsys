#!/usr/bin/env python3
"""Report the active environment and check CuTe MoK prerequisites on the GPU node."""

import argparse
import faulthandler
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def command(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
        return {"returncode": result.returncode, "output": (result.stdout + result.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-gpus", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--import-timeout", type=int, default=120, help="Dump stacks and exit if one import hangs")
    args = parser.parse_args()
    if args.import_timeout < 1:
        parser.error("--import-timeout must be positive")
    print(f"Checking environment on {platform.node()} with {sys.executable}", file=sys.stderr, flush=True)
    from importlib import metadata

    report = {
        "host": platform.node(),
        "python": sys.version,
        "executable": sys.executable,
        "architecture": platform.machine(),
        "libc": platform.libc_ver(),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    }
    packages = (
        "torch",
        "nvidia-cutlass-dsl",
        "apache-tvm-ffi",
        "cuda-python",
        "cuda-bindings",
        "triton",
        "nvidia-cudnn-cu13",
        "nvidia-cublas",
        "nvidia-nccl-cu13",
        "pytest",
    )
    report["packages"] = {}
    for name in packages:
        try:
            report["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            report["packages"][name] = None
    nvcc = shutil.which("nvcc") or str(Path(sys.executable).parent / "nvcc")
    print("Checking compiler and GPU topology", file=sys.stderr, flush=True)
    report["nvcc"] = command(nvcc, "--version")
    report["gpus"] = command("nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total", "--format=csv")
    report["topology"] = command("nvidia-smi", "topo", "-m")
    print(json.dumps({key: report[key] for key in ("nvcc", "gpus", "topology")}, indent=2), file=sys.stderr, flush=True)
    errors = []
    for name in ("torch", "cudnn", "cutlass", "tvm_ffi", "pytest"):
        print(f"Importing {name}", file=sys.stderr, flush=True)
        faulthandler.dump_traceback_later(args.import_timeout, exit=True)
        try:
            module = importlib.import_module(name)
            report[name + "_path"] = str(module.__file__)
        except Exception as error:  # noqa: BLE001 -- report each import failure and continue diagnostics
            errors.append(f"import {name}: {type(error).__name__}: {error}")
        finally:
            faulthandler.cancel_dump_traceback_later()
    try:
        import torch

        report["torch_cuda"] = torch.version.cuda
        report["nccl"] = torch.cuda.nccl.version()
        report["cudnn_backend"] = torch.backends.cudnn.version()
        count = torch.cuda.device_count()
        report["visible_gpus"] = count
        if count != args.expect_gpus:
            errors.append(f"Expected {args.expect_gpus} visible GPUs, got {count}")
        report["capabilities"] = [torch.cuda.get_device_capability(i) for i in range(count)]
        if any(cap not in ((10, 0), (10, 3)) for cap in report["capabilities"]):
            errors.append("CuTe MoK requires SM100 or SM103")
        if not torch.version.cuda or int(torch.version.cuda.split(".")[0]) < 13:
            errors.append("CuTe MoK requires PyTorch built with CUDA 13")
    except Exception as error:  # noqa: BLE001 -- preserve the report when CUDA initialization fails
        errors.append(f"PyTorch runtime: {error}")
    try:
        print("Checking CuTe MoK API and DSL gate", file=sys.stderr, flush=True)
        import cudnn
        import cudnn.moe_ep.cutemok
        from cudnn.moe_ep._cutemok.cutedsl._version_gate import require_cutedsl

        report["cutemok_dsl"] = require_cutedsl()
        source = Path(cudnn.__file__).resolve().parents[2]
        report["cudnn_source"] = str(source)
        report["cudnn_revision"] = command("git", "-C", str(source), "rev-parse", "HEAD")
        report["cudnn_changes"] = command("git", "-C", str(source), "status", "--short")
    except Exception as error:  # noqa: BLE001 -- report extension/compiler errors without losing other checks
        errors.append(f"CuTe MoK: {error}")
    maps = Path("/proc/self/maps")
    if maps.exists():
        report["loaded_cuda_libraries"] = sorted(
            {
                line.split()[-1]
                for line in maps.read_text().splitlines()
                if any(lib in line for lib in ("libcudnn", "libcublas", "libnccl", "libcudart"))
            }
        )
    report["errors"] = errors
    report["passed"] = not errors
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
