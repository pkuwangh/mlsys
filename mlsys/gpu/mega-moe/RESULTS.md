# MoE benchmark results

[Runbook](README.md) · [Environment setup](SETUP.md) · [Traces](PROFILING.md)

[December 11 imbalance test](results/imbalance-20261211/README.md): MoK handles 4× receive load with fixed activation buffers; Dist-MoE traps at scratch factor 1.5 and passes at factor 4, adding 4.844 GiB scratch/GPU.

**Latest:** [aligned Qwen3-235B full suite](results/qwen235b-aligned-20261210/README.md)
and [eight fresh traces with GPU metrics](results/nsys-qwen235b-20261210/README.md).
Combined-graph pair medians: Dist-MoE 6.990 ms, cuDNN MoK 7.155 ms,
NCCL EP + TE 7.521 ms, HybridEP + TE 8.044 ms, NCCL EP + compiled torch
8.121 ms, DeepEP + TE 8.287 ms. Shape: H4096/I1536/E128/K8, T8192/rank,
balanced routing. The report retains startup, memory, raw samples and controls.

Earlier Qwen comparisons use synthetic inputs, routing and weights on four B300s:
T/rank=8192, H=4096, I=1024, E=512, K=10, BF16, routed experts only.
Timing covers eager dispatch, expert computation, combine and backward, with
100 warmup / 100 measured pairs and the slowest rank per sample. Initial
cuDNN runs with a shared expert are identified separately below.

[NCCL EP versus Dist-MoE investigation](results/nccl-dist-analysis-20261209/README.md):
trace breakdown and matched eager/CUDA-graph controls on `umb-b300-dp-199`.

[Qwen3-235B alignment](results/mr17935-aligned-20261210/README.md):
E=128, top-k=8, I=1536, balanced routing and combined graphs. Dist-MoE 6.993 ms,
NCCL EP + TE 7.514 ms, NCCL EP + compiled torch 8.135 ms per forward/backward pair.

## Qwen comparison

All five selected backends have BF16 routed-expert forward/backward results
on four B300s at the shape above. Each row identifies its sizing mode; the
detailed sections below retain every run, startup costs, memory measurements, and
source/environment details.

| Backend | Receive sizing | Forward ms | Backward ms | Pair ms | Peak allocated GiB/GPU |
|---|---|---:|---:|---:|---:|
| cuDNN CuTe MoK | Native | 2.771 | 4.626 | 7.395 | 10.561 |
| Dist-MoE | GPU counts, factor 1.5 | 3.785 | 4.796 | 8.577 | 11.613 |
| HybridEP + TE | GPU counts, factor 1.5 | 4.814 | 6.729 | 11.552 | 9.818 |
| HybridEP + TE | CPU counts | 4.831 | 6.658 | 11.489 | 9.114 |
| NCCL EP + TE | GPU counts, factor 1.5 | 3.043 | 4.947 | 7.988 | 9.798 |
| NCCL EP + TE | CPU counts | 3.112 | 4.827 | 7.949 | 9.095 |
| DeepEP v2 + TE | GPU counts, worst case | 3.281 | 5.361 | 8.640 | 16.598 |
| DeepEP v2 + TE | CPU counts | 3.005 | 4.921 | 7.929 | 9.097 |

## cuDNN and Dist-MoE, December 9

Both runs used PyTorch 2.14.0+cu132, CuTe DSL 4.8.0, BF16, EP4,
8192 tokens/rank, H=4096, I=1024, E=512, K=10, and **routed experts only**.
Dist-MoE revision: `aebc6d1170c1`; cuDNN Frontend: `7a18952e6466`.
Timing uses eager forward/backward, 100 warmup pairs and 100 measured pairs,
with CUDA events and the slowest rank per sample. The inputs and routes are
fixed synthetic random tensors. No CUDA graphs or optimizer are included.

| Library | Forward ms | Backward ms | Pair ms | Peak allocated GiB/GPU |
|---|---:|---:|---:|---:|
| cuDNN CuTe MoK | 2.771 | 4.626 | 7.395 | 10.561 |
| Dist-MoE BF16 pipeline | 3.785 | 4.796 | 8.577 | 11.613 |

Dist-MoE's pair latency was **16.0% higher**, with most of the difference in
forward. Pair ranges were 7.304–7.707 ms for CuTe MoK and 8.494–8.914 ms for
Dist-MoE. First/last-ten medians were 7.528/7.342 ms and 8.739/8.614 ms,
respectively. Every sample is retained in the JSON files.

| Library | Prepare s | First forward/backward s | Peak reserved GiB/GPU | Post-run device-used GiB/GPU |
|---|---:|---:|---:|---:|
| cuDNN CuTe MoK | 17.288 | 0.226 | 10.916 | 13.970 |
| Dist-MoE | 0.256 | 18.594 | 17.527 | 21.340 |

Prepare and first-call times exclude imports and use the maximum over ranks.
CuTe MoK compiles during prepare; Dist-MoE compiles on the first call.
Peak allocated memory covers the measured phase. Reserved memory also includes
allocator blocks retained from setup, compilation and the finite-value check.
Device-used memory includes allocations outside PyTorch's allocator.

Dist-MoE used 3.047 GiB of scratch and a 2.312 GiB saved-activation slot per
rank, with no host overflow. The planner reports 2.031 GiB as the maximum useful
saved-state capacity; the configured 1.5 save factor reserves an extra 0.281 GiB.
Receive counts were 81,680 / 81,867 / 82,061 / 82,072 rows, below the 122,880-row
scratch capacity. The saved-state budget covers these routes without recomputation.

Validation passed: Dist-MoE's 49 configuration/planner tests (128 subtests),
output and all four gradient comparisons on one, two and four GPUs, and both
CuTe MoK BF16 correctness cases on every rank under DSL 4.8.0. Across the
Dist-MoE checks, output relative L2 error was at most 0.000096 and gradient
relative L2 error at most 0.003055. All benchmark outputs and gradients were finite.

Results: `results/dist-moe-check-ep{1,2,4}.{log,json}`,
`results/dist-moe-qwen-t8192.{log,json}`,
`results/cutemok-check-dsl48.log`, and
`results/cutemok-routed-qwen-t8192-dsl48.{log,json}`.

## HybridEP results, December 9

Validated on `umb-b300-dp-187`, four B300s, with HybridEP `4e890fd19a3a`,
TE 2.19.0, PyTorch 2.14.0+cu132, cuBLASLt 13.6.3 and cuDNN 9.26.1.1.
The process's loaded-library paths confirm the selected cuBLAS/cuDNN wheels.
The Qwen case uses 8192 tokens/rank, H=4096, I=1024, E=512, K=10,
BF16 routed experts only, and 100 warmup / 100 measured eager pairs.

| Backend / run | Forward ms | Backward ms | Pair ms | Peak PyTorch allocated GiB/GPU |
|---|---:|---:|---:|---:|
| CuTe MoK, earlier matched run | 2.771 | 4.626 | 7.395 | 10.561 |
| Dist-MoE, earlier matched run | 3.785 | 4.796 | 8.577 | 11.613 |
| HybridEP + TE | 4.790 | 6.748 | 11.544 | 9.818 |
| HybridEP + TE, repeat | 4.789 | 6.754 | 11.545 | 9.818 |
| HybridEP + TE, GC diagnostic | 4.795 | 6.752 | 11.559 | 9.818 |

HybridEP + TE's median pair latency was 56.1% higher than CuTe MoK and
34.6% higher than Dist-MoE in these eager runs. Both HybridEP runs had
15.574 GiB peak reserved and 17.586 GiB post-run device-used memory per GPU.
Imports took 7.54 / 8.36 s, context preparation 0.045 / 0.046 s, and first
forward/backward including runtime compilation 27.20 / 27.13 s. Each complete
benchmark launch took about 52–53 s. `NVRTC_PATH` and `CURAND_PATH` avoid TE's
recursive search through the entire micromamba environment during import.

Output and all four gradient comparisons passed on every rank for
T=64, H=256, I=256, E=16, K=4. Maximum relative L2 error was 0.004629 for
the output and 0.005834 across gradients, using the same tolerances as the
Dist-MoE check. The Qwen warmup's output and all gradient tensors were finite,
and overflow checks passed. Each rank's received rows fit within 122,880 rows;
expert alignment pads the work to 98,304 rows/rank.

The first run's pair range was 11.422–14.740 ms; the repeat's was
11.426–15.529 ms. Both contained two forward-latency spikes, preserved in
the samples. First/last-ten medians were 11.530/11.542 ms and
11.588/11.547 ms, respectively.

A third run with `--trace-gc` recorded Python collection events per rank,
iteration and direction. Its pair range was 11.445–11.809 ms; the large spikes
did not recur. Each rank recorded one generation-0 collection lasting only
0.034–0.037 ms, during backward. The cause of the earlier forward spikes
remains unconfirmed. All samples contribute to the reported summaries.
The diagnostic's imports / prepare / first pair took 8.21 / 0.045 / 27.05 s;
its memory measurements matched the other two runs.

Logs and JSON: `results/hybridep-check-ep4.*`,
`results/hybridep-qwen-t8192.*`, and `results/hybridep-qwen-t8192-repeat.*`.
The GC diagnostic is `results/hybridep-qwen-t8192-gc.*`.
The earlier separate-weight check is retained as `hybridep-check-ep4-discrete.*`;
its 128-expert failure is recorded in `hybridep-qwen-t8192-discrete64-limit.log`.

## NCCL EP results, December 9

Four B300s on `umb-b300-dp-187`, BF16 routed experts, T/rank=8192,
H=4096, I=1024, E=512, K=10. Eager full forward/backward, 100 warmup and
100 measured pairs; median of the slowest rank per sample.

| Backend / run | Forward ms | Backward ms | Pair ms | Peak PyTorch allocated GiB/GPU |
|---|---:|---:|---:|---:|
| CuTe MoK, earlier matched run | 2.771 | 4.626 | 7.395 | 10.561 |
| Dist-MoE, earlier matched run | 3.785 | 4.796 | 8.577 | 11.613 |
| HybridEP + TE, earlier run | 4.790 | 6.748 | 11.544 | 9.818 |
| NCCL EP + TE | 3.041 | 4.897 | 7.946 | 9.798 |
| NCCL EP + TE, GC diagnostic repeat | 3.048 | 4.934 | 7.978 | 9.798 |

NCCL EP + TE's first-run pair median was 31.2% lower than HybridEP + TE,
7.4% lower than Dist-MoE, and 7.4% higher than CuTe MoK. The earlier runs
used NCCL 2.30.7; this NCCL EP environment uses 2.32.7.

Peak reserved memory was 15.572 GiB/GPU and post-run device-used memory
18.312 GiB/GPU in both runs. Imports took 7.00 / 8.43 s, context preparation
0.741 / 0.764 s, and the first forward/backward pair 26.078 / 0.796 s.
The first run populated the NCCL EP disk cache; the repeat reused it.
Complete launches took approximately 50 / 29 s.

The first run's pair range was 7.736–11.403 ms, with one spike at iteration 3.
First/last-ten medians were 7.944/7.948 ms. The GC diagnostic repeat ranged
7.700–8.532 ms, with first/last-ten medians 8.013/8.086 ms. Each rank recorded
one generation-0 collection at iteration 20 during backward, lasting
0.035–0.039 ms. The earlier spike's cause remains unconfirmed. All samples
are retained and included in the summaries.

Both Qwen runs passed finite output/gradient and receive-capacity checks.
Receive counts were [81680, 81867, 82061, 82072], padded to 98,304 rows/rank,
within the 122,880-row budget. Small-shape output and all gradient checks passed on every rank, both
before and after changing routes on the same handle. Maximum relative L2
error was 0.004688 for output and 0.005834 across gradients, using the same
PyTorch reference and tolerances as HybridEP.

Raw results: `results/nccl-ep-qwen-t8192.*`,
`results/nccl-ep-qwen-t8192-gc.*`, and `results/nccl-ep-check-ep4-update.*`.
The initial correctness run is `results/nccl-ep-check-ep4.*`. Setup failures
are retained as `nccl-ep-check-ep4-cuda-core-floor.log` and
`nccl-ep-qwen-t8192-build-version-check.log`.

## CPU-sync results, December 9

Fresh paired runs on four B300s at `umb-b300-dp-187`: BF16 Qwen routed
experts, T/rank=8192, H=4096, I=1024, E=512, K=10, with 100 warmup and
100 measured pairs. Package versions are listed in [SETUP.md](SETUP.md).
CPU sync reduced receive tensor allocation from 122,880 to 98,304 rows/rank;
expert work retained the same padded counts. Finite output/gradient, capacity,
and allocated-row checks passed in every run.

| Backend / CPU sync | Forward ms | Backward ms | Pair ms | Peak allocated GiB/GPU |
|---|---:|---:|---:|---:|
| HybridEP off | 4.814 | 6.729 | 11.552 | 9.818 |
| HybridEP on | 4.831 | 6.658 | 11.489 | 9.114 |
| NCCL EP off | 3.043 | 4.947 | 7.988 | 9.798 |
| NCCL EP on | 3.112 | 4.827 | 7.949 | 9.095 |
| NCCL EP on, GC repeat | 3.120 | 4.828 | 7.955 | 9.095 |

Pair latency changed by -0.54% for HybridEP and -0.49% for NCCL EP. Forward
increased by 0.017 / 0.069 ms, while backward decreased by 0.071 / 0.120 ms.
Total latency was approximately unchanged at this shape; peak PyTorch allocation
fell by 0.703 GiB/GPU for each backend. These are native CPU-sizing modes with
smaller receive tensors and corresponding library paths. Expert GEMMs still
consume GPU counts through the same TE packed-weight implementation.

Maximum over ranks; startup and memory values are recorded separately:

| Backend / CPU sync | Import s | Prepare s | First pair s | Reserved GiB/GPU | Device used GiB/GPU |
|---|---:|---:|---:|---:|---:|
| HybridEP off | 6.110 | 0.041 | 27.205 | 15.574 | 17.586 |
| HybridEP on | 7.835 | 0.038 | 26.289 | 14.730 | 16.742 |
| NCCL EP off | 6.835 | 0.771 | 0.800 | 15.572 | 18.312 |
| NCCL EP on | 8.067 | 0.754 | 0.828 | 14.729 | 17.469 |
| NCCL EP on, GC repeat | 7.115 | 0.767 | 0.941 | 14.729 | 17.469 |

HybridEP off/on pair ranges were 11.466–11.876 / 11.379–11.728 ms.
NCCL EP off/on ranges were 7.837–8.174 / 7.537–11.166 ms. The NCCL EP
CPU-sync run had one spike at iteration 86. A repeat with GC tracing measured
7.955 ms median, range 7.710–8.338 ms; each rank recorded one generation-0
collection at iteration 15 during backward, lasting 0.034–0.040 ms. The spike
did not recur and its cause remains unconfirmed. All samples remain in the
JSON files and contribute to their medians.

First/last-ten pair medians, in the table's run order:
- HybridEP off: 11.605/11.527 ms.
- HybridEP on: 11.482/11.491 ms.
- NCCL EP off: 7.977/8.047 ms.
- NCCL EP on: 7.919/7.825 ms.
- NCCL EP on, GC repeat: 8.221/7.887 ms.

Raw logs and JSON are `results/hybridep-qwen-sync-{off,on}.*`,
`results/nccl-ep-qwen-sync-{off,on}.*`, and `results/nccl-ep-qwen-sync-on-gc.*`.
Small-shape correctness is in `results/{hybridep,nccl-ep}-cpu-sync-check.*`.

## DeepEP results, December 9

Four B300s on `umb-b300-dp-187`, BF16, EP4, T/rank=8192, H=4096,
I=1024, E=512, K=10, routed experts only. Same synthetic seed, TE weights,
100 warmup / 100 measured pairs, CUDA event timing and slowest-rank medians.
Physical and logical domains both reported `[1, 4]`; runtime NCCL was 2.32.7.

| CPU sync | Forward ms | Backward ms | Pair ms | Peak allocated GiB/GPU | Receive rows/rank |
|---|---:|---:|---:|---:|---:|
| Off | 3.281 | 5.361 | 8.640 | 16.598 | 360,448 |
| On | 3.005 | 4.921 | 7.929 | 9.097 | 98,304 |
| Off, repeat | 3.281 | 5.355 | 8.638 | 16.598 | 360,448 |

CPU-count sizing reduced the pair median by 8.2% and peak PyTorch allocation
by 7.500 GiB/GPU. Its 7.929 ms pair time is close to NCCL EP + TE's 7.949 ms
CPU-sync result. Both expert workloads contain the same 98,304 padded valid
rows; DeepEP's GPU-count path allocates substantially larger tensors.

| CPU sync | Import s | Prepare s | First pair s | Reserved GiB/GPU | Device used GiB/GPU |
|---|---:|---:|---:|---:|---:|
| Off | 8.976 | 1.364 | 28.235 | 18.852 | 20.861 |
| On | 10.528 | 1.482 | 6.427 | 14.729 | 16.738 |
| Off, repeat | 10.897 | 1.372 | 0.623 | 18.852 | 20.861 |

DeepEP's reported communication buffer was 272,629,760 bytes per rank in
all three runs. Complete launches took approximately 55 / 35 / 31 seconds.
The two original modes populated different JIT specializations; the off repeat
reused the cached kernels.

Output and all four gradient comparisons passed on four ranks with CPU sync
off and on, including changed routes. Maximum output relative L2 was 0.004688;
maximum gradient relative L2 was 0.005834. Full Qwen runs passed finite-value,
receive-row-count, and capacity checks. The native GPU-count allocation matches
the worst-case formula; CPU sync allocated exactly the padded route counts.

Pair ranges and first/last-ten medians:

- Off: range 8.479–12.484 ms; first/last 8.704/8.601 ms.
- On: range 7.791–8.099 ms; first/last 7.971/7.919 ms.
- Off, repeat: range 8.485–9.361 ms; first/last 8.733/8.577 ms.

The first off run had spikes at iterations 12 (12.484 ms) and 24 (11.075 ms).
The repeat retained essentially the same median, 8.638 ms, without those large
spikes. Their cause remains unconfirmed; all samples are retained. Subsequent
trace collection is documented in [PROFILING.md](PROFILING.md).

Logs and JSON: `results/deepep-check-sync-{off,on}.*`,
`results/deepep-qwen-sync-{off,on}.*`, and `results/deepep-qwen-sync-off-repeat.*`.
Build log: `results/build-deepep.log`. Setup failures are retained in
`results/build-deepep-missing-elfutils.log` and
`results/deepep-check-gin-init-failure.log`.

## Initial cuDNN validation, December 8

On December 8, 2026, launched through `run_gpu.py --node umb-b300-084`:

- Environment check: **passed**, four SM103 B300s, NV18 between every GPU pair,
  driver 620.70.10, editable cuDNN Frontend revision `39ffe6fcd15d`.
- Communication check: **all five checks passed** across four ranks.
- BF16 forward/backward correctness: **two tests passed on each of four ranks**,
  with and without the shared expert; no skips. Includes input/router/expert
  weight gradients against the upstream PyTorch reference.
- Qwen-shaped forward/backward runs at 512, 2048, and 8192 tokens/rank:
  **passed**, including the finite output/gradient checks.

Measured BF16 EP4 eager operator times, with the default shared expert. Medians
use the slowest rank per sample. Preparation includes compilation and workspace
allocation, excludes Python imports, and is the maximum over ranks. Memory is
the maximum rank's PyTorch peak allocated memory during measurement.

| Tokens/rank | Warmup / samples | Forward ms | Backward ms | Prepare s | Peak allocated GiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 5 / 20 | 1.086 | 1.731 | 27.18 | 10.322 |
| 2048 | 5 / 20 | 1.218 | 2.054 | 25.47 | 10.384 |
| 8192 | 5 / 20 | 2.952 | 4.736 | 25.14 | 10.632 |
| 8192 | 50 / 50 | 3.089 | 5.005 | 25.30 | 10.632 |
| 8192 | 100 / 100, telemetry enabled | 3.035 | 4.943 | 25.48 | 10.632 |

Peak reserved memory was 10.834 / 10.846 / 11.025 GiB for 512 / 2048 / 8192
tokens; post-run device memory used was 12.599 / 12.869 / 14.080 GiB. The two
longer-warmup 8192 runs had the same allocated/reserved/device-used memory as
the original 8192 run.

The original 8192 run's pair time increased from 6.836 ms on its first sample
to a 7.686 ms median. With 100 warmup calls, the pair median was 7.979 ms
(range 7.869–8.179 ms). Telemetry sampled every 100 ms showed power reaching
roughly 1100 W against the 1100 W limit, with SM clocks varying during the
workload (GPU 0: 1290–1387 MHz in the high-utilization, >600 W samples).
Use the same warmup and clock/power settings for backend comparisons. All raw
samples, including the shorter-warmup runs, remain in the JSON files.

The telemetry run used `nvidia-smi` in a separate process with
`--query-gpu=timestamp,index,clocks.current.sm,clocks.current.memory,power.draw,power.limit,temperature.gpu,utilization.gpu --format=csv --loop-ms=100`.
Its output is `results/umb-b300-084-qwen-t8192-telemetry.csv`.

Logs and the environment JSON are in `results/umb-b300-084-*`. The scripts'
syntax, lint, and `--help` paths also pass locally.

Broader backend comparison: [461B benchmark plan](MOE_461B_BENCHMARK_PLAN.md).


### December 9 rerun: umb-b300-dp-187

The complete rerun took approximately **4.4 minutes** through `run_gpu.py`:
environment check, all five communication checks, two BF16 correctness cases
on each of four ranks, then the three Qwen-shaped benchmarks. Every step passed.
The node has four SM103 B300s with NV18 links and driver 620.70.10. Package
versions match the December 8 run. The editable Frontend was at `7a18952e6466`
with a clean working tree; its tracked CuTe MoK sources match `39ffe6fcd15d`.

| Tokens/rank | Warmup / samples | Forward ms | Backward ms | Prepare s | Peak allocated GiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 5 / 20 | 0.965 | 1.726 | 16.59 | 10.322 |
| 2048 | 5 / 20 | 1.099 | 2.047 | 16.53 | 10.384 |
| 8192 | 100 / 100, telemetry enabled | 2.942 | 4.953 | 16.39 | 10.632 |

Measurement scope and aggregation are the same as above: eager full operator,
BF16, EP4, shared expert included, median of the slowest rank per sample.
At 8192 tokens, the pair median was **7.894 ms**, versus **7.979 ms** on the
previous node (1.1% lower). Its sample range was 7.784–8.199 ms; first/last-ten
pair medians were 7.923/7.876 ms. GPU power limits were 1100 W, with observed
peaks near that limit.

Peak reserved memory was 10.834 / 10.846 / 11.025 GiB for 512 / 2048 / 8192
tokens. Post-run device memory used was 12.599 / 12.869 / 14.080 GiB. Raw samples,
source revision, environment, test logs, and telemetry are saved separately
under `results/umb-b300-dp-187-*`; the original node's results are preserved.
