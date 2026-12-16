#!/usr/bin/env python3
"""Benchmark Dist-MoE BF16 routed experts; use --check on a small shape for reference parity."""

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


def check_reference(inputs, routes, dy, output, gradients):
    """Compare a small distributed case to a global, per-expert PyTorch MoE."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    rank, size = dist.get_rank(), dist.get_world_size()

    def gather(value):
        parts = [torch.empty_like(value) for _ in range(size)]
        dist.all_gather(parts, value.detach())
        return torch.cat(parts)

    x, scores, w13, w2 = [gather(v).requires_grad_() for v in inputs]
    ids, global_dy = gather(routes), gather(dy)
    # BF16 projections, FP32 SwiGLU and score reduction, matching the public API.
    combined = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for expert in range(w13.shape[0]):
        tokens, slots = torch.where(ids == expert)
        gate, up = F.linear(x[tokens], w13[expert]).chunk(2, dim=-1)
        hidden = (F.silu(gate.float()) * up.float()).to(x.dtype)
        contribution = F.linear(hidden, w2[expert]).float() * scores[tokens, slots, None]
        combined = combined.index_add(0, tokens, contribution)
    reference = combined.to(x.dtype)
    ref_grads = torch.autograd.grad(reference, (x, scores, w13, w2), global_dy)
    expected = [reference.chunk(size)[rank], *(g.chunk(size)[rank] for g in ref_grads)]
    metrics = {}
    for name, actual, target in zip(("output", "dx", "dscores", "dw13", "dw2"), (output, *gradients), expected):
        a, b = actual.float().flatten(), target.float().flatten()
        relative_l2 = ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
        cosine = F.cosine_similarity(a, b, dim=0).item()
        # Match upstream's BF16 two-rank tolerances, including aggregate checks.
        is_weight = name in ("dw13", "dw2")
        rtol = 0.02 if name == "output" else 0.03
        atol = 1.0 if is_weight else rtol
        limit = 0.005 if name == "output" else (0.015 if is_weight else 0.01)
        torch.testing.assert_close(actual, target, rtol=rtol, atol=atol)
        assert relative_l2 < limit, (name, relative_l2, limit)
        assert cosine > (0.999 if name == "output" else 0.995), (name, cosine)
        metrics[name] = {"relative_l2": relative_l2, "cosine": cosine}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=512, help="Tokens per rank")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=512, help="Global routed expert count")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--routing", choices=("random", "balanced"), default="random")
    parser.add_argument(
        "--cuda-graph-pair", action="store_true", help="Capture forward+backward in one graph; report pair timing only"
    )
    parser.add_argument("--scratch-factor", type=float, default=1.5)
    parser.add_argument(
        "--save-factor", type=float, default=1.5, help="Saved-activation capacity factor; 0 forces recomputation"
    )
    parser.add_argument("--check", action="store_true", help="Compare output and all gradients to PyTorch")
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
    import faulthandler

    faulthandler.dump_traceback_later(180, repeat=True)
    print("Importing PyTorch and Dist-MoE", flush=True)
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.check and (args.tokens > 256 or args.hidden > 512 or args.experts > 32):
        parser.error("--check is for small shapes: T<=256, H<=512, E<=32")
    if args.warmup < 1 or args.iterations < 1:
        parser.error("--warmup and --iterations must be positive")
    if args.experts < 1 or not 1 <= args.topk <= min(args.experts, 255):
        parser.error("Require experts > 0 and 1 <= topk <= min(experts, 255)")

    import dataclasses
    import importlib.metadata
    from datetime import UTC

    import dist_moe
    import torch
    import torch.distributed as dist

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
    config = dist_moe.Config(
        max_num_local_input_tokens=t,
        hidden_dim=h,
        intermediate_dim=i,
        top_k=args.topk,
        num_experts=args.experts,
        max_moe_layers_per_activation_slot=1,
        device_scratch_capacity_factor=args.scratch_factor,
        activation_slot_capacity_factor=args.save_factor,
    )
    memory_plan = dist_moe.plan_memory(config, ep_size=size, device=device)
    if max(received) > memory_plan.total_scratch_capacity_rows:
        raise ValueError("Fixed routes exceed scratch capacity; increase --scratch-factor")
    if rank == 0:
        print(memory_plan.explain(), flush=True)
        print("Creating context and compiling first forward/backward", flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    started = time.perf_counter()
    context = dist_moe.create_context(group=dist.group.WORLD, config=config, device=device)
    torch.cuda.synchronize()
    prepare_seconds = time.perf_counter() - started
    # Match bench_cutemok's RNG order and mathematical gate/up/down weights.
    gate = randn((local_experts, i, h), h**-0.5)
    up = randn((local_experts, i, h), h**-0.5)
    w13 = torch.cat((gate, up), dim=1).requires_grad_()
    del gate, up
    w2 = randn((local_experts, h, i), i**-0.5).requires_grad_()
    x.requires_grad_()
    router_weights.requires_grad_()
    inputs = (x, router_weights, w13, w2)

    @moe_profile.stage("moe/forward")
    def forward():
        return dist_moe.routed_experts(x, routes, router_weights, w13, w2, context)

    @moe_profile.stage("moe/backward")
    def backward(result):
        return torch.autograd.grad(result, inputs, dy)

    torch.cuda.synchronize()
    started = time.perf_counter()
    result = forward()
    grads = backward(result)
    torch.cuda.synchronize()
    first_pair_seconds = time.perf_counter() - started
    correctness = None
    if args.check:
        correctness = check_reference(inputs, routes, dy, result, grads)
        print(f"Rank {rank}: output and four gradients PASS {correctness}", flush=True)
    del result, grads

    for iteration in range(args.warmup):
        result = forward()
        grads = backward(result)
        if iteration == 0:
            values = [result, *grads]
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
        "correctness": correctness,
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
        source = Path(dist_moe.__file__).resolve().parents[1]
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
            "dist_moe_source": str(source),
            "dist_moe_revision": revision,
            "dist_moe_changes": dirty,
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "config": dataclasses.asdict(config),
            "memory_plan": dataclasses.asdict(memory_plan),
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
    context.close()
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
