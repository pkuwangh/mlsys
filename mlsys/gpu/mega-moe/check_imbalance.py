#!/usr/bin/env python3
"""Switch balanced -> hot-rank -> balanced routing inside one captured BF16 MoE graph."""

import argparse
import dataclasses
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from moe_graph import capture_pair
from moe_routing import make_routing


def check_hot_reference(x, scores, gate, up, down, dy, output, gradients, topk):
    """Check all hot experts against one-expert-at-a-time PyTorch forward/backward."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    rank, size = dist.get_rank(), dist.get_world_size()

    def gather(value):
        parts = [torch.empty_like(value) for _ in range(size)]
        dist.all_gather(parts, value.detach())
        return torch.cat(parts)

    # Global inputs give each reference weight gradient one accumulation, avoiding
    # a BF16 partial-gradient reduction. Only one expert's autograd state is live.
    global_x = gather(x).requires_grad_()
    global_dy, global_scores = gather(dy), gather(scores)
    expected_output = torch.zeros_like(global_x, dtype=torch.float32)
    expected_dx = torch.zeros_like(global_x, dtype=torch.float32)
    expected_scores = torch.zeros_like(global_scores)
    expected_weights = [torch.zeros_like(w) for w in (gate, up, down)]
    for expert in range(topk):
        weights = [w[expert].detach().clone() for w in (gate, up, down)]
        for weight in weights:
            dist.broadcast(weight, src=0)
            weight.requires_grad_()
        g, u, d = weights
        hidden = (F.silu(F.linear(global_x, g).float()) * F.linear(global_x, u).float()).to(x.dtype)
        y = F.linear(hidden, d)
        with torch.no_grad():
            expected_output.add_(y.float() * global_scores[:, expert, None])
            expected_scores[:, expert] = (global_dy.float() * y.float()).sum(-1)
        d_y = (global_dy.float() * global_scores[:, expert, None]).to(x.dtype)
        dx, *dw = torch.autograd.grad(y, (global_x, *weights), d_y)
        expected_dx.add_(dx.float())
        if rank == 0:
            for target, value in zip(expected_weights, dw):
                target[expert].copy_(value)
        del weights, g, u, d, hidden, y, d_y, dx, dw
    expected = [
        expected_output.chunk(size)[rank].to(x.dtype),
        expected_dx.chunk(size)[rank].to(x.dtype),
        expected_scores.chunk(size)[rank],
        *expected_weights,
    ]
    metrics = {}
    for name, actual, target in zip(
        ("output", "dx", "dscores", "dgate", "dup", "ddown"), (output, *gradients), expected
    ):
        a, b = actual.float(), target.float()
        difference = a - b
        norm = b.norm().item()
        relative_l2 = difference.norm().item() / max(norm, 1e-12)
        max_abs = difference.abs().max().item()
        # BF16 GEMM/gradient accumulation order differs; zero-reference experts
        # must still have exactly zero gradients (all experts on ranks 1..3).
        if norm == 0:
            assert torch.count_nonzero(a).item() == 0, (name, max_abs)
        else:
            assert torch.isfinite(a).all().item(), name
            assert relative_l2 < (0.01 if name == "output" else 0.03), (name, relative_l2)
        metrics[name] = {"relative_l2": relative_l2, "max_abs": max_abs, "reference_norm": norm}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cutemok", "dist_moe"), required=True)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=1536)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--scratch-factor", type=float, default=1.5)
    parser.add_argument("--save-factor", type=float, default=1.5)
    parser.add_argument("--macrobatch", type=int, default=65536)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tokens < 512 or args.tokens % 256 or min(args.warmup, args.iterations) < 1:
        parser.error("Require tokens >=512 divisible by 256 and positive warmup/iterations")

    import torch
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=3))
    rank, size = dist.get_rank(), dist.get_world_size()
    if size != 4 or args.experts % size or not 1 <= args.topk <= args.experts // size:
        raise ValueError("Use EP4 with topk <= local experts")
    t, h, i, local_experts = args.tokens, args.hidden, args.intermediate, args.experts // size
    rng = torch.Generator(device=device).manual_seed(42 + rank)

    def randn(shape, scale):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=rng).mul_(scale)

    x, dy = randn((t, h), 1), randn((t, h), h**-0.5)
    balanced, scores = make_routing("balanced", t, args.experts, args.topk, rank, size, device, rng)
    hot = torch.arange(args.topk, device=device, dtype=torch.int32).expand(t, -1).contiguous()
    routes = balanced.clone()
    gate, up = (randn((local_experts, i, h), h**-0.5) for _ in range(2))
    down = randn((local_experts, h, i), i**-0.5)
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "world_size": size,
        "balanced_rows_per_rank": t * args.topk,
        "hot_rows_by_rank": [size * t * args.topk, 0, 0, 0],
        "hot_rows_per_active_expert": size * t,
        "phases": {},
    }

    def save(status):
        if rank == 0:
            report["status"] = status
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
            print(status, flush=True)

    context = plan = None
    setup_started = time.perf_counter()
    if args.backend == "cutemok":
        import cudnn
        from cudnn.moe_ep.cutemok import CuteMoKConfig, cutemok_backward, cutemok_forward, cutemok_prepare

        source = Path(cudnn.__file__).resolve().parents[2]
        # Budget metadata for every possible routed row from the outset. The
        # activation macrobatch stays fixed through both routing distributions.
        config = CuteMoKConfig(
            macrobatch_size=args.macrobatch, minibatch_size=args.minibatch, schedule_capacity_multiplier=1.0
        )
        plan = cutemok_prepare(
            config,
            dist.group.WORLD,
            device=device,
            max_tokens_per_rank=t,
            hidden_size=h,
            intermediate_size=i,
            num_local_experts=local_experts,
            topk=args.topk,
            has_shared=False,
        )
        report["schedule_capacity_rows"] = plan.workspace.schedule_capacity
        report["activation_macrobatch_rows"] = args.macrobatch
        report["hot_macrobatches_rank0"] = math.ceil(size * t * args.topk / args.macrobatch)

        def forward():
            return cutemok_forward(x, routes, scores, None, None, None, gate, up, down, plan=plan, config=config)

        def backward(result):
            return cutemok_backward(
                dy,
                x,
                scores,
                None,
                None,
                None,
                gate,
                up,
                down,
                result["schedule"],
                result["forward_context"],
                plan=plan,
                config=config,
            )

        def tensors(result, grads):
            return (
                result["output"],
                *(grads[k] for k in ("d_x", "d_router_weights", "d_w_routed_gate", "d_w_routed_up", "d_w_routed_down")),
            )
    else:
        import dist_moe

        source = Path(dist_moe.__file__).resolve().parents[1]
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
        report["memory_plan"] = dataclasses.asdict(memory_plan)
        # Deliberately use the public API directly, allowing its native routing
        # capacity check to report overflow instead of our benchmark's precheck.
        context = dist_moe.create_context(group=dist.group.WORLD, config=config, device=device)
        w13 = torch.cat((gate, up), dim=1).requires_grad_()
        x.requires_grad_()
        scores.requires_grad_()
        down.requires_grad_()

        def forward():
            return dist_moe.routed_experts(x, routes, scores, w13, down, context)

        def backward(result):
            return torch.autograd.grad(result, (x, scores, w13, down), dy)

        def tensors(result, grads):
            dx, dscores, dw13, ddown = grads
            return result, dx, dscores, dw13[:, :i], dw13[:, i:], ddown

    report["config"] = dataclasses.asdict(config)
    report["source"] = str(source)
    report["revision"] = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    report["source_changes"] = subprocess.check_output(["git", "-C", str(source), "status", "--short"], text=True)
    torch.cuda.synchronize()
    report["setup_seconds"] = time.perf_counter() - setup_started
    save("warming_balanced")
    for _ in range(args.warmup):
        result = forward()
        grads = backward(result)
        del result, grads
    started = time.perf_counter()
    _, _, cleanup, replay = capture_pair(forward, backward, args.warmup, combined=True, result_tensors=tensors)
    report["graph_setup_seconds"] = time.perf_counter() - started
    route_address = routes.data_ptr()
    for phase, selected_routes in (("balanced", balanced), ("hot", hot), ("balanced_again", balanced)):
        routes.copy_(selected_routes)
        torch.cuda.synchronize()
        assert routes.data_ptr() == route_address
        dist.barrier()
        save(phase + "_running")
        torch.cuda.reset_peak_memory_stats()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(args.iterations):
            dist.barrier()
            start.record()
            result, grads = replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        output, *gradients = tensors(result, grads)
        finite = all(torch.isfinite(value).all().item() for value in (output, *gradients))
        assert finite, (rank, phase, "non-finite output or gradients")
        local = {
            "rank": rank,
            "samples_ms": samples,
            "finite": finite,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "device_used_bytes": torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0],
        }
        if args.backend == "cutemok":
            schedule, saved = result["schedule"], result["forward_context"]
            local["scheduled_rows"] = schedule.num_tokens.item()
            local["saved_activation_shapes"] = {
                key: list(getattr(saved, key).shape)
                for key in ("x_routed", "gate_routed", "up_routed", "hidden_routed")
            }
        if phase == "hot":
            local["reference"] = check_hot_reference(x, scores, gate, up, down, dy, output, gradients, args.topk)
            print(f"Rank {rank}: hot output and all gradients match PyTorch", flush=True)
        gathered = [None] * size
        dist.all_gather_object(gathered, local)
        slowest = [max(r["samples_ms"][n] for r in gathered) for n in range(args.iterations)]
        report["phases"][phase] = {"pair_median_ms": statistics.median(slowest), "ranks": gathered}
        save(phase + "_passed")
        del result, grads, output, gradients
    cleanup()
    if context is not None:
        context.close()
    save("passed")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
