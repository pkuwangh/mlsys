#!/usr/bin/env python3
"""Benchmark a synthetic Qwen-shaped BF16 MoE layer under torchrun; no model checkpoint."""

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
from moe_routing import make_routing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=512, help="Tokens per rank (multiple of 256, >=512)")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=512, help="Global routed expert count")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--routing", choices=("random", "balanced"), default="random")
    parser.add_argument("--cuda-graph-pair", action="store_true", help="Capture forward+backward in one graph")
    parser.add_argument(
        "--no-shared-expert",
        dest="shared_expert",
        action="store_false",
        help="Omit the default ungated shared SwiGLU expert",
    )
    parser.add_argument("--fwd-comm-sms", type=int, default=40)
    parser.add_argument("--bwd-comm-sms", type=int, default=28)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--macrobatch", type=int, default=131072)
    parser.add_argument("--profile", action="store_true", help="Capture steady-state Nsight trace with NVTX labels")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="Rank-0 JSON result path")
    args = parser.parse_args()
    if args.tokens < 512 or args.tokens % 256:
        parser.error("--tokens must be >=512 and divisible by 256")
    if args.warmup < 1 or args.iterations < 1:
        parser.error("--warmup and --iterations must be positive")
    if args.experts < 1 or not 1 <= args.topk <= min(args.experts, 255):
        parser.error("Require experts > 0 and 1 <= topk <= min(experts, 255)")

    import dataclasses
    import importlib.metadata
    from datetime import UTC

    import torch
    import torch.distributed as dist

    # isort: split
    # Load PyTorch's CUDA libraries before the editable cuDNN extension.
    import cudnn
    from cudnn.moe_ep.cutemok import CuteMoKConfig, cutemok_backward, cutemok_forward, cutemok_prepare

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
    rank, size = dist.get_rank(), dist.get_world_size()
    if size not in (1, 4, 8, 16, 32, 64) or args.experts % size:
        raise ValueError("Use supported EP size dividing --experts")
    local_experts = args.experts // size
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)

    def randn(shape, scale=1.0, rng=generator):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng).mul_(scale)

    h, i, t = args.hidden, args.intermediate, args.tokens
    x = randn((t, h))
    dy = randn((t, h), h**-0.5)
    routes, router_weights = make_routing(args.routing, t, args.experts, args.topk, rank, size, device, generator)
    # One-time setup for these fixed routes. Scheduler rows are padded to 256
    # per expert, which dominates at small T and large expert counts.
    counts = torch.bincount(routes.flatten().long(), minlength=args.experts)
    dist.all_reduce(counts)
    padded = ((counts + 255) // 256 * 256).view(size, local_experts).sum(dim=1)
    max_padded_rows = int(padded.max().item())
    rows_per_factor = t * args.topk
    capacity_factor = max(2, (size + 1) // 2, (max_padded_rows + rows_per_factor - 1) // rows_per_factor)
    del counts, padded
    config = CuteMoKConfig(
        fwd_num_comm_sms=args.fwd_comm_sms,
        bwd_num_comm_sms=args.bwd_comm_sms,
        minibatch_size=args.minibatch,
        macrobatch_size=args.macrobatch,
        schedule_capacity_multiplier=capacity_factor / size,
    )
    if rank == 0:
        print(
            f"Preparing BF16 EP{size}, T/rank={t}, H={h}, I={i}, E={args.experts}, K={args.topk}; "
            f"schedule rows={capacity_factor * rows_per_factor} (needed {max_padded_rows}); "
            "compilation may take minutes",
            flush=True,
        )
    torch.cuda.synchronize()
    dist.barrier()
    started = time.perf_counter()
    plan = cutemok_prepare(
        config,
        dist.group.WORLD,
        device=device,
        max_tokens_per_rank=t,
        hidden_size=h,
        intermediate_size=i,
        num_local_experts=local_experts,
        topk=args.topk,
        has_shared=args.shared_expert,
    )
    torch.cuda.synchronize()
    prepare_seconds = time.perf_counter() - started
    shapes = ((i, h), (i, h), (h, i))
    routed = tuple(randn((local_experts, *shape), shape[-1] ** -0.5) for shape in shapes)
    shared_rng = torch.Generator(device=device).manual_seed(args.seed + 100000)
    shared = (
        tuple(randn(shape, shape[-1] ** -0.5, shared_rng) for shape in shapes) if args.shared_expert else (None,) * 3
    )

    @moe_profile.stage("moe/forward")
    def forward():
        return cutemok_forward(x, routes, router_weights, *shared, *routed, plan=plan, config=config)

    @moe_profile.stage("moe/backward")
    def backward(result):
        return cutemok_backward(
            dy,
            x,
            router_weights,
            *shared,
            *routed,
            result["schedule"],
            result["forward_context"],
            plan=plan,
            config=config,
        )

    first_pair_seconds = None
    for iteration in range(args.warmup):
        if iteration == 0:
            torch.cuda.synchronize()
            started = time.perf_counter()
        result = forward()
        grads = backward(result)
        if iteration == 0:
            torch.cuda.synchronize()
            first_pair_seconds = time.perf_counter() - started
            values = [result["output"], *(v for v in grads.values() if v is not None)]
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
        print("Warmup and finite-value check passed; measuring eager forward/backward", flush=True)
    graph_step = graph_cleanup = None
    graph_setup_seconds = None
    if args.cuda_graph_pair:
        from moe_graph import capture_pair

        def result_tensors(result, gradients):
            return (result["output"], *(v for v in gradients.values() if v is not None))

        started = time.perf_counter()
        forward, backward, graph_cleanup, graph_step = capture_pair(
            forward, backward, args.warmup, combined=True, result_tensors=result_tensors, profile=args.profile
        )
        graph_setup_seconds = time.perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    samples = []
    start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    moe_profile.start(args.profile)
    for _ in range(args.iterations):
        dist.barrier()  # Outside the timed interval; ranks begin each pair together.
        start.record()
        if graph_step is not None:
            result, grads = graph_step()
        else:
            result = forward()
            middle.record()
            grads = backward(result)
        end.record()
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
    local = {
        "rank": rank,
        "cuda_graph_setup_and_validation_seconds": graph_setup_seconds,
        "prepare_seconds": prepare_seconds,
        "first_pair_seconds": first_pair_seconds,
        "samples_ms": samples,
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
        source = Path(cudnn.__file__).resolve().parents[2]
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(source), "status", "--short"], text=True).strip()
        report = {
            "timestamp": datetime.now(UTC).isoformat(),
            "host": platform.node(),
            "gpu": torch.cuda.get_device_name(),
            "world_size": size,
            "local_experts": local_experts,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
            "cutlass_path": __import__("cutlass").__file__,
            "cudnn_source": str(source),
            "cudnn_revision": revision,
            "cudnn_changes": dirty,
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "config": dataclasses.asdict(config),
            "max_padded_route_rows": max_padded_rows,
            "schedule_capacity_rows": capacity_factor * rows_per_factor,
            "precision": "bf16",
            "mode": "cuda_graph_pair" if args.cuda_graph_pair else "eager_full_operator",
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
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["median_ms"], indent=2), flush=True)
        print(f"Saved {args.output}", flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    plan = None
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
