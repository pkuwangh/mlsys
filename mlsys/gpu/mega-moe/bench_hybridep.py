#!/usr/bin/env python3
"""Benchmark HybridEP + Transformer Engine BF16 routed experts under torchrun."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import moe_profile
from bench_dist_moe import check_reference
from moe_routing import make_routing


def main(backend="hybridep"):
    parser = argparse.ArgumentParser(description=f"Benchmark {backend} + TE BF16 routed experts under torchrun.")
    parser.add_argument("--tokens", type=int, default=512, help="Tokens per rank")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=512, help="Global routed expert count")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--routing", choices=("random", "balanced"), default="random")
    parser.add_argument(
        "--cuda-graph-pair", action="store_true", help="Capture forward+backward in one graph; report pair timing only"
    )
    parser.add_argument("--capacity-factor", type=float, default=1.5)
    parser.add_argument(
        "--cpu-sync", action="store_true", help="Read routing counts on CPU and allocate exact padded receive rows"
    )
    parser.add_argument("--comm-sms", type=int, default=48)
    if backend == "nccl_ep":
        parser.add_argument("--expert-impl", choices=("te", "torch"), default="te")
        parser.add_argument(
            "--compile-experts",
            action="store_true",
            help="torch.compile the torch expert region, including GPU offsets and pointwise work",
        )
    if backend == "hybridep":
        parser.add_argument("--preprocessing-sms", type=int, default=32)
    parser.add_argument("--check", action="store_true", help="Compare output and all gradients to PyTorch")
    parser.add_argument("--trace-gc", action="store_true", help="Record CPU garbage collections during timing")
    parser.add_argument(
        "--cuda-graph", action="store_true", help="Replay captured forward/backward to diagnose launch overhead"
    )
    parser.add_argument("--profile", action="store_true", help="Capture steady-state Nsight trace with NVTX labels")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="Rank-0 JSON result path")
    args = parser.parse_args()
    if args.cuda_graph and args.cuda_graph_pair:
        parser.error("Choose --cuda-graph or --cuda-graph-pair")
    if (args.cuda_graph or args.cuda_graph_pair) and args.cpu_sync:
        parser.error("--cuda-graph requires GPU counts (omit --cpu-sync)")
    if backend == "nccl_ep" and args.compile_experts and args.expert_impl != "torch":
        parser.error("--compile-experts requires --expert-impl torch")
    import faulthandler

    faulthandler.dump_traceback_later(180, repeat=True)
    print(f"Importing PyTorch, {backend} and Transformer Engine", flush=True)
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.check and (args.tokens > 256 or args.hidden > 512 or args.experts > 32):
        parser.error("--check is for small shapes: T<=256, H<=512, E<=32")
    if args.warmup < 1 or args.iterations < 1:
        parser.error("--warmup and --iterations must be positive")
    if args.experts < 1 or not 1 <= args.topk <= min(args.experts, 255):
        parser.error("Require experts > 0 and 1 <= topk <= min(experts, 255)")

    import_started = time.perf_counter()
    import importlib.metadata
    from datetime import UTC

    import torch
    import torch.distributed as dist
    import transformer_engine
    import transformer_engine_torch as tex

    if backend == "hybridep":
        import deep_ep
        from hybridep_adapter import HybridExperts as Experts
    elif backend == "deepep":
        import deep_ep
        from deepep_adapter import DeepExperts as Experts
    else:
        import nccl.ep
        from nccl_ep_adapter import NcclExperts as Experts

    import_seconds = time.perf_counter() - import_started
    if tex.get_cublasLt_version() != 130603:
        raise RuntimeError("Expected cuBLASLt 13.6.3; launch with --backend-env hybridep")
    if backend in ("nccl_ep", "deepep"):
        import ctypes
        import sys

        nccl_path = (
            Path(sys.prefix)
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages/nvidia/nccl/lib/libnccl.so.2"
        )
        version = ctypes.c_int()
        status = ctypes.CDLL(str(nccl_path)).ncclGetVersion(ctypes.byref(version))
        if status != 0 or version.value != 23207:
            raise RuntimeError(f"Expected NCCL runtime 23207, got {version.value}, status {status}")
    print(f"TE {transformer_engine.__version__}, cuBLASLt {tex.get_cublasLt_version()}", flush=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
    rank, size = dist.get_rank(), dist.get_world_size()
    if args.experts % size:
        raise ValueError("Use supported EP size dividing --experts")
    local_experts = args.experts // size
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)

    def randn(shape, scale=1.0, rng=generator):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng).mul_(scale)

    h, i, t = args.hidden, args.intermediate, args.tokens
    x = randn((t, h))
    dy = randn((t, h), h**-0.5)
    routes, router_weights = make_routing(args.routing, t, args.experts, args.topk, rank, size, device, generator)
    counts = torch.bincount(routes.flatten().long(), minlength=args.experts)
    dist.all_reduce(counts)
    received = counts.view(size, local_experts).sum(dim=1).tolist()
    padded = ((counts + 255) // 256 * 256).view(size, local_experts).sum(dim=1).tolist()
    capacity = max(int(t * args.topk * args.capacity_factor + 255) // 256 * 256, local_experts * 256)
    if backend == "deepep":
        # DeepEP's public GPU-count mode reserves its native worst-case expanded layout.
        worst_rows = size * t * min(args.topk, local_experts) + 255 * local_experts
        capacity = (worst_rows + 255) // 256 * 256
    if not args.cpu_sync and max(padded) > capacity:
        raise ValueError("Padded receive rows exceed capacity; increase --capacity-factor")
    if rank == 0:
        print(f"Receive rows {received}, padded {padded}, capacity {capacity}", flush=True)
    # Match bench_cutemok's RNG order and mathematical gate/up/down weights.
    gate = randn((local_experts, i, h), h**-0.5)
    up = randn((local_experts, i, h), h**-0.5)
    w13 = torch.cat((gate, up), dim=1).requires_grad_()
    del gate, up
    w2 = randn((local_experts, h, i), i**-0.5).requires_grad_()
    x.requires_grad_()
    router_weights.requires_grad_()
    torch.cuda.synchronize()
    dist.barrier()
    started = time.perf_counter()
    extra = {"topk": args.topk} if backend != "hybridep" else {"preprocessing_sms": args.preprocessing_sms}
    if backend == "nccl_ep":
        extra.update(expert_impl=args.expert_impl, compile_experts=args.compile_experts)
    context = Experts(dist.group.WORLD, t, w13, w2, capacity, args.comm_sms, cpu_sync=args.cpu_sync, **extra)
    torch.cuda.synchronize()
    prepare_seconds = time.perf_counter() - started
    inputs = (x, router_weights, *context.weights)

    @moe_profile.stage("moe/forward")
    def forward():
        return context(x, routes, router_weights)

    @moe_profile.stage("moe/backward")
    def backward(result):
        return torch.autograd.grad(result, inputs, dy)

    torch.cuda.synchronize()
    started = time.perf_counter()
    result = forward()
    grads = backward(result)
    torch.cuda.synchronize()
    first_pair_seconds = time.perf_counter() - started
    context.check_overflow()
    expected_receive_rows = padded[rank] if args.cpu_sync else capacity
    if context.last_receive_rows != expected_receive_rows:
        raise RuntimeError(f"Allocated {context.last_receive_rows} rows, expected {expected_receive_rows}")
    correctness = None
    if args.check:
        correctness = check_reference(
            (x, router_weights, w13, w2), routes, dy, result, context.pack_weight_gradients(grads)
        )
        print(f"Rank {rank}: output and four gradients PASS {correctness}", flush=True)
    del result, grads
    updated_routing_correctness = None
    if args.check:
        original_routes = routes
        routes = routes.roll(1, dims=0)
        result = forward()
        grads = backward(result)
        updated_routing_correctness = check_reference(
            (x, router_weights, w13, w2), routes, dy, result, context.pack_weight_gradients(grads)
        )
        print(f"Rank {rank}: updated routing output and gradients PASS {updated_routing_correctness}", flush=True)
        routes = original_routes
        del result, grads

    for iteration in range(args.warmup):
        result = forward()
        grads = backward(result)
        if iteration == 0:
            values = [result, *context.pack_weight_gradients(grads)]
            finite = all(torch.isfinite(value).all().item() for value in values)
            failed = torch.tensor(int(not finite), device=device)
            dist.all_reduce(failed)
            if failed.item():
                raise RuntimeError("Non-finite output or gradient")
            del values, failed
        del result, grads
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print("Warmup and finite-value check passed; preparing measurement", flush=True)
    graph_cleanup = None
    graph_step = None
    graph_setup_seconds = None
    if args.cuda_graph or args.cuda_graph_pair:
        from moe_graph import capture_pair

        started = time.perf_counter()
        forward, backward, graph_cleanup, graph_step = capture_pair(
            forward, backward, args.warmup, combined=args.cuda_graph_pair, profile=args.profile
        )
        graph_setup_seconds = time.perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    samples = []
    start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    gc_events = []
    phase = "barrier"
    iteration = -1
    gc_started = {}

    def trace_gc(action, info):
        generation = info["generation"]
        if action == "start":
            gc_started[generation] = (time.perf_counter(), iteration, phase)
        else:
            started, sample, stage = gc_started.pop(generation)
            gc_events.append(
                {
                    "iteration": sample,
                    "phase": stage,
                    "generation": generation,
                    "duration_ms": (time.perf_counter() - started) * 1000,
                }
            )

    if args.trace_gc:
        import gc

        gc.callbacks.append(trace_gc)
    moe_profile.start(args.profile)
    for iteration in range(args.iterations):
        phase = "barrier"
        dist.barrier()  # Outside the timed interval; ranks begin each pair together.
        start.record()
        if graph_step is not None:
            phase = "pair"
            result, grads = graph_step()
        else:
            phase = "forward"
            result = forward()
            middle.record()
            phase = "backward"
            grads = backward(result)
        end.record()
        phase = "synchronize"
        end.synchronize()
        samples.append(
            [
                None if graph_step else start.elapsed_time(middle),
                None if graph_step else middle.elapsed_time(end),
                start.elapsed_time(end),
            ]
        )
        del result, grads
    moe_profile.stop(args.profile)
    if graph_cleanup is not None:
        graph_cleanup()
        del forward, backward
    if args.trace_gc:
        gc.callbacks.remove(trace_gc)
    context.check_overflow()
    local = {
        "rank": rank,
        "cuda_graph_setup_and_validation_seconds": graph_setup_seconds,
        "allocated_receive_rows": context.last_receive_rows,
        "import_seconds": import_seconds,
        "prepare_seconds": prepare_seconds,
        "first_pair_seconds": first_pair_seconds,
        "correctness": correctness,
        "updated_routing_correctness": updated_routing_correctness,
        "samples_ms": samples,
        "gc_events": gc_events,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "free_bytes_after_run": torch.cuda.mem_get_info()[0],
        "total_bytes": torch.cuda.mem_get_info()[1],
    }
    gathered = [None] * size
    dist.all_gather_object(gathered, local)
    if rank == 0:
        # Keep every sample; summarize the slowest rank for each iteration/direction.
        slowest = [
            [None if args.cuda_graph_pair and d < 2 else max(r["samples_ms"][n][d] for r in gathered) for d in range(3)]
            for n in range(args.iterations)
        ]
        if backend == "hybridep":
            source = Path(deep_ep.__file__).resolve().parents[1]
            backend_info = {
                "hybridep_source": str(source),
                "hybridep_revision": subprocess.check_output(
                    ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
                ).strip(),
                "hybridep_changes": subprocess.check_output(
                    ["git", "-C", str(source), "status", "--short"], text=True
                ).strip(),
            }
        elif backend == "deepep":
            source = Path(deep_ep.__file__).resolve().parents[1]
            backend_info = {
                "deepep_version": deep_ep.__version__,
                "deepep_source": str(source),
                "deepep_revision": subprocess.check_output(
                    ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
                ).strip(),
                "deepjit_revision": subprocess.check_output(
                    ["git", "-C", str(source / "third-party/deep_jit"), "rev-parse", "HEAD"], text=True
                ).strip(),
                "deepep_changes": subprocess.check_output(
                    ["git", "-C", str(source), "status", "--short"], text=True
                ).strip(),
                "nccl_runtime_version": version.value,
                "torch_nccl_build_version": torch.cuda.nccl.version(),
                "routing": "fresh expanded dispatch each forward; 256-row zero padding; cached layout only in backward",
                "communication_buffer_bytes": context.buffer.num_bytes,
                "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN"),
                "physical_domain": context.buffer.get_physical_domain_size(),
                "logical_domain": context.buffer.get_logical_domain_size(),
            }
        else:
            backend_info = {
                "nccl_ep_path": nccl.ep.__file__,
                "packages": {
                    n: importlib.metadata.version(n)
                    for n in ("nccl-extensions", "nccl4py", "nvidia-nccl-cu13", "cuda-core")
                },
                "nccl_runtime_version": version.value,
                "torch_nccl_build_version": torch.cuda.nccl.version(),
                "routing": "handle.update inside every forward; HT expert-major; 256-row padding; trap on overflow",
            }
        report = {
            "timestamp": datetime.now(UTC).isoformat(),
            "host": platform.node(),
            "gpu": torch.cuda.get_device_name(),
            "world_size": size,
            "local_experts": local_experts,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "backend": backend,
            **backend_info,
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "receive_capacity_rows": None if args.cpu_sync else capacity,
            "receive_sizing": "CPU count read and exact padded rows" if args.cpu_sync else "fixed capacity, GPU counts",
            "padded_rows_by_rank": padded,
            "transformer_engine": transformer_engine.__version__,
            "transformer_engine_path": transformer_engine.__file__,
            "cublaslt_version": tex.get_cublasLt_version(),
            "cudnn_version": torch.backends.cudnn.version(),
            "loaded_cuda_libraries": sorted(
                {
                    line.split()[-1]
                    for line in Path("/proc/self/maps").read_text().splitlines()
                    if any(lib in line for lib in ("libcublas", "libcudnn", "libnccl"))
                }
            ),
            "activation": (
                "torch SwiGLU, router weight applied after down projection"
                if getattr(args, "expert_impl", "te") == "torch"
                else "TE ScaledSwiGLU, router weight applied before down projection"
            ),
            "execution": (
                "GPU expert counts, torch._grouped_mm, masked capacity tails"
                if getattr(args, "expert_impl", "te") == "torch"
                else "GPU expert counts, TE op-fuser, no activation recomputation or delayed wgrad"
            ),
            "weight_layout": "output-first tensors"
            if getattr(args, "expert_impl", "te") == "torch"
            else "single_grouped_weight (packed GroupedTensor)",
            "received_rows_by_rank": received,
            "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
            "cutlass_path": __import__("cutlass").__file__,
            "precision": "bf16",
            "mode": "cuda_graph_pair"
            if args.cuda_graph_pair
            else "cuda_graph_separate"
            if args.cuda_graph
            else "eager_full_operator",
            "mean_rank_median_pair_ms": statistics.mean(
                statistics.median(row[2] for row in r["samples_ms"]) for r in gathered
            ),
            "median_ms": {
                name: None if args.cuda_graph_pair and d < 2 else statistics.median(row[d] for row in slowest)
                for d, name in enumerate(("forward", "backward", "pair"))
            },
            "slowest_rank_samples_ms": slowest,
            "ranks": gathered,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
        print(json.dumps(report["median_ms"], indent=2), flush=True)
        print(f"Saved {args.output}", flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    if backend in ("nccl_ep", "deepep"):
        context.close()
    context = None
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
