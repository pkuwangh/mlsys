# Standalone MoE benchmarks

Compare cuDNN CuTe MoK, Dist-MoE, HybridEP + TE, NCCL EP + TE, and DeepEP v2 + TE
on **four B300s**. Inputs, routing and weights are synthetic; no model files
are needed. The current Qwen3-235B comparison uses **8192 tokens/rank, H=4096, I=1536,
E=128, top-k=8, BF16, balanced routing, routed experts only**.

- [Setup and dependency versions](SETUP.md): pinned builds, environments and backend behavior.
- [Results](RESULTS.md): comparison table, startup/memory costs, correctness and all measured runs.
- [Aligned full-suite results](results/qwen235b-aligned-20261210/README.md): all backends with combined CUDA graphs.
- [Shape and execution controls](results/mr17935-aligned-20261210/README.md): balanced routing, TE versus torch experts, and combined CUDA graphs.
- [Expert imbalance test](results/imbalance-20261211/README.md): fixed MoK activations, Dist-MoE overflow and larger-scratch control.
- [Profiling](PROFILING.md): Nsight collection, GPU metrics and trace validation.
- [Latest traces](results/nsys-qwen235b-20261210/README.md): eight captures with GPU metrics on `umb-b300-dp-199`.
- [461B benchmark plan](MOE_461B_BENCHMARK_PLAN.md).

## Prepare

Run from the repository root with the existing `mlsys-gpu` environment:

```bash
micromamba activate mlsys-gpu
BENCH="$PWD/mlsys/gpu/mega-moe"
NODE=umb-b300-dp-199
OUT="$BENCH/results/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
```

Use `run_gpu.py` for GPU execution and shared absolute output paths. Keep the
allocation's GPU visibility settings, and run backends sequentially.

For a new node or environment, check imports/topology and communication first:

```bash
python run_gpu.py --node "$NODE" --log-file "$OUT/environment.log" \
  "$BENCH/check_env.py" --expect-gpus 4 --output "$OUT/environment.json"
python run_gpu.py --node "$NODE" --log-file "$OUT/communication.log" \
  "$BENCH/run_distributed.py" --nproc 4 --timeout-seconds 300 check_comm.py
```

The communication check covers NCCL all-reduce, symmetric-memory mappings,
multicast mapping, peer reads and peer writes.

## Benchmark

Select a backend; the case statement chooses its installed environment:

```bash
BACKEND=hybridep  # cutemok, dist_moe, hybridep, nccl_ep, deepep
EXTRA=()
case "$BACKEND" in
  cutemok)  VENV=dist-moe; ENV=default; EXTRA=(--no-shared-expert) ;;
  dist_moe) VENV=dist-moe; ENV=default ;;
  hybridep) VENV=hybridep; ENV=hybridep ;;
  nccl_ep)  VENV=nccl-ep; ENV=nccl_ep ;;
  deepep)   VENV=deepep; ENV=deepep ;;
esac

python run_gpu.py --node "$NODE" \
  --python "$BENCH/.venv-$VENV/bin/python" \
  --log-file "$OUT/$BACKEND.log" \
  "$BENCH/run_distributed.py" --backend-env "$ENV" --nproc 4 \
  --timeout-seconds 1200 "bench_$BACKEND.py" "${EXTRA[@]}" \
  --tokens 8192 --hidden 4096 --intermediate 1536 --experts 128 --topk 8 \
  --routing balanced --cuda-graph-pair --warmup 100 --iterations 100 \
  --output "$OUT/$BACKEND.json"
```

Timing covers a combined forward/backward CUDA graph containing dispatch,
expert computation and combine; router generation is outside timing. JSON retains every rank's samples,
versions, startup costs and memory measurements. Summaries use the median of
the slowest rank per iteration. cuDNN and Dist-MoE both use DSL 4.8.0 here.

**Correctness:** before benchmarking a new build, use the same launcher with
these script arguments and separate check output names:

| Backend | Script and arguments |
|---|---|
| cuDNN | `check_cutemok.py` (use `--timeout-seconds 1800`) |
| Dist-MoE | `bench_dist_moe.py --check --tokens 32 --hidden 256 --intermediate 256 --experts 16 --topk 4 --warmup 1 --iterations 2 --output PATH` |
| HybridEP / NCCL EP / DeepEP | `bench_BACKEND.py --check --tokens 64 --hidden 256 --intermediate 256 --experts 16 --topk 4 --warmup 1 --iterations 2 --output PATH` |

Expect output and input/router/expert-weight gradient checks to pass on every
rank; cuDNN runs two upstream BF16 cases per rank. For Dist-MoE, also check
`--nproc 1` and `2`. The TE adapters check changed routes as well.

**Options:** NCCL EP supports `--expert-impl torch --compile-experts` to use
compiled torch grouped GEMMs instead of TE. For CPU-count sizing, omit
`--cuda-graph-pair` and add `--cpu-sync` (HybridEP, NCCL EP or DeepEP).
Use separate output names. [Setup details](SETUP.md#cpu-count-sizing-comparison)
describe the native buffer sizing paths. Script defaults retain the original
E=512, K=10, I=1024 random-routing workload; pass the aligned flags above.

## Collect traces

The wrapper selects the backend environment and captures 20 forward/backward
pairs after 100 warmup pairs, with NVTX labels and Nsight GPU metrics:

```bash
python run_gpu.py --node "$NODE" --log-file "$OUT/$BACKEND-profile.log" \
  "$BENCH/profile_moe.py" --backend "$BACKEND" --shape qwen235b \
  --cuda-graph-pair --output-dir "$OUT"
```

For matched HybridEP eager controls, omit `--cuda-graph-pair` and run once
with GPU counts and once with `--cpu-sync`. See [PROFILING.md](PROFILING.md)
for collection commands, SQLite export, and coverage checks.
