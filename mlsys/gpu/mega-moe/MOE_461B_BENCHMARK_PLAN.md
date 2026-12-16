# 461B MoE training backend comparison

Draft — 2026-12-08. Goal: choose a training backend and activation-memory policy for the 461B model by measuring complete forward/backward latency, peak memory, and training-step throughput.

Available hardware: **B300**. Run the Qwen sanity check locally on B300, recording its topology and local Cursor/CuTe speedup alongside the PR's GB300 reference. GB300 access is not a prerequisite for this plan.

## Initial Qwen qualification — December 9, 2026

Completed standalone BF16 routed-expert forward/backward tests for cuDNN CuTe
MoK, Dist-MoE, HybridEP + TE, NCCL EP + TE, and DeepEP v2 + TE on four B300s.
The three transport adapters also have CPU-count sizing results. Reproduction
commands are in the [mega-moe runbook](../../gpu/mega-moe/README.md), with
[versions and setup](../../gpu/mega-moe/SETUP.md) and
[all results](../../gpu/mega-moe/RESULTS.md). Six Nsight captures, including
HybridEP with CPU sync off/on, are linked from the
[profiling guide](../../gpu/mega-moe/PROFILING.md).
Next: analyze these traces, then extend to the 461B shapes.

## Model and production baseline

Source: [phase-1 launcher](repos/megatron-lm/production/ultra_461b_phase1.sh), branch `ultra-prod`, commit `bd1421cd27e09c4c587d06e9ec3e43ecfe069a60`.

| Item | Configuration |
|---|---|
| Model | 94 layers; first dense, then 93 MoE layers |
| Hidden / routed latent width | 4,096 / 2,048 |
| Routed experts | 512 total; top-16; SwiGLU intermediate width 1,536 |
| Shared expert | One; intermediate width 1,536, operating on full hidden width |
| Router | FP32 sigmoid scores, expert bias/QBK3, top-k scaling factor 2.5 |
| Parallelism | TP1, expert TP1, EP16, CP4, PP4 with VPP7 |
| Tokens | Sequence length 32,768; microbatch 1; fixed physical input of 8,448 rows per CP rank, including padding |
| Precision | BF16 production baseline |
| Existing implementation | HybridEP + TE grouped experts; communication SMs 48, preprocessing SMs 32 |
| Existing optimizations | Explicit EP overlap, shared-expert overlap, delayed weight gradients, CUDA graphs, paged activation stash, FC1/SwiGLU recomputation |
| Receive capacity | Factor 3.0; production fallback replays overflowing steps droplessly |

At EP16 there are 32 experts per rank. With every input row active, balanced routing gives `8,448 × 16 = 135,168` expert rows/rank; the factor-3 bound is 405,504. Real valid-row counts depend on the padding mask. Capture both physical and valid counts.

Keep the router, latent down projection, normalization before latent up projection, latent up projection, and shared expert in the existing model wrapper. Initially replace only the routed-expert operation at width 2,048. This preserves the full-width shared expert and the model's routing behavior.

## Candidates

| Candidate | What to test | Priority |
|---|---|---|
| **HybridEP + existing TE experts** | Reproduce current production settings; then tune communication and memory policy | Baseline |
| **NCCL EP + the same TE experts** | High-throughput dispatch/combine; validate backward, fixed-capacity GPU counts, and graph integration | Primary |
| **Dist-MoE** | BF16 standard pipeline; separately MXFP8 staged and Mega pipelines; save/recompute budgets | Primary |
| **cuDNN CuTe MoK** | Routed-only BF16 and MXFP8; minibatch/macrobatch sweeps | Primary |
| **DeepEP v2 + the same TE experts** | Additional transport baseline; GPU-count path where supported by the adapter | Additional |
| **Original Cursor MoK** | Reference for CuTe MoK's scheduling, recomputation, and memory tradeoff | Additional; qualify routed-only model compatibility |
| **PyTorch all-to-all + reference experts** | Small correctness cases and a conventional performance reference | Reference |

Communication libraries need an expert-compute implementation; fused backends supply both. Compare complete routed-expert operations for every candidate, with dispatch/combine breakdowns for transport candidates. Preserve the same TE compute configuration when comparing transports.

Keep BF16 and MXFP8 results in separate tables. Dist-MoE's BF16 path and its MXFP8 Mega path have different fusion boundaries. MXFP8 experiments include weight preparation/update costs and activation quantization; retain production precision for the surrounding wrapper initially.

## Execution plan

### 0. Reproduce a published CuTe MoK benchmark

Use **Qwen3.5-397B-A17B** from [cuDNN Frontend PR #2767](https://github.com/NVIDIA/cudnn-frontend/pull/2767) as the setup sanity check before the 461B comparison. Reproduce the isolated MoE benchmark with synthetic inputs and weights. Keep this model shape as a second workload for the other backend adapters afterward.

Published starting case: **GB300, EP8, 8,192 tokens/rank, H=4,096, I=1,024, 512 experts, top-10**, random routing, shared-expert output gate disabled. Preserve the benchmark's shared-expert computation and activation settings.

Published kernel-only targets; configurations are `macrobatch / minibatch / communication SMs`:

| Precision / direction | Cursor MoK config | Cursor ms | CuTe MoK config | CuTe ms | Speedup |
|---|---|---:|---|---:|---:|
| BF16 forward | 131072 / 8192 / 36 | 2.533 | 131072 / 8192 / 28 | 1.924 | 1.32× |
| BF16 backward | 131072 / 8192 / 44 | 4.426 | 131072 / 8192 / 16 | 3.288 | 1.35× |
| MXFP8 forward | 131072 / 8192 / 56 | 2.487 | 131072 / 16384 / 56 | 1.920 | 1.30× |
| MXFP8 backward | 131072 / 8192 / 56 | 3.691 | 131072 / 16384 / 36 | 2.903 | 1.27× |

Match the PR's timing: slowest-rank p50 of 30 samples, averaging each implementation's two processes in Cursor/CuTe/CuTe/Cursor order; backward immediately after its own forward. Use its GPU-spin timing harness for kernel-only results. The public-call measurement excludes schedule construction. CuTe uses `comm_tile_shape="auto"`.

Reproduction procedure:

1. Archive the PR tables, benchmark commands/harness, measured revisions, routing seed, runtime versions, and clock/power settings. Resolve missing measurement provenance before interpreting deviations; record later revisions as separate runs.
2. Run the harness's output/all-gradient correctness checks, then the BF16 case at the listed settings; follow with MXFP8. Warm both directions independently. Use the PR harness's timing policy for this phase.
3. Compare absolute times and local Cursor/CuTe speedups. Investigate repeatable slowdowns greater than 10% on matching hardware, or loss of the reported advantage, before using the setup to rank 461B backends. This is our initial investigation threshold.
4. Run on the available B300 GPUs. Record topology and clocks and establish the local Cursor/CuTe comparison; use the GB300 numbers as the published reference when diagnosing differences.
5. Re-run this case through our common harness and reconcile timing boundaries, fusion settings, and memory usage against the original harness. Keep raw samples and discrepancies; review unresolved discrepancies before proceeding to the main performance sweep.

### 1. Freeze configurations and qualify adapters

- Record exact commits, local patches, TE/PyTorch/CUDA/CuTe/NCCL versions, compiler flags, and cache paths. The current HybridEP build script defaults to `4e890fd`; verify the actual loaded build and production overlays.
- Use separate environments where HybridEP and DeepEP v2 installation conflicts would replace each other's modules.
- Define one adapter contract: latent inputs, top-k IDs, FP32 routing weights, expert weights, padding mask; return outputs and gradients for inputs, weights, and routing weights.
- Verify activation formula, gate/up layout, expert ownership, route-weight placement, padding exclusion, gradient dtype/accumulation, and shared-expert separation. Record support gaps before tuning.
- Confirm the selected cuDNN implementation is `cudnn.moe_ep.cutemok`. Pin a revision supporting routed-only execution. Qualify original MoK's corresponding path before including it.

#### Build requirements for B300

Use Python **3.12** and target **SM103**. Choose wheels/toolchains for the host's actual CPU architecture (`uname -m`); the production overlay and PR ran on aarch64. The following distinguishes source requirements from measured environments.

| Component | Requirement / build selection |
|---|---|
| CUDA toolkit | CuTe MoK requires the CUDA-13 DSL build; original MoK requires a full CUDA 13.x toolkit and matching PyTorch CUDA major/minor. Use **13.0 Update 3** with `torch 2.14.0+cu130` for the initial comparison environment. |
| PyTorch | Dist-MoE requires **≥2.14**; original MoK **≥2.10,<3**; CuTe MoK documents **≥2.9**, CUDA 13. **2.14.0+cu130** matches the production and Dist-MoE documented stacks. |
| CUTLASS DSL | Pin **`nvidia-cutlass-dsl[cu13]==4.8.0`**: CuTe MoK requires ≥4.8.0; inspected Dist-MoE metadata accepts ≥4.6.0.dev0 through **4.8.0 inclusive**. Original MoK uses ThunderKittens C++ headers instead. |
| TVM FFI | **`apache-tvm-ffi==0.1.13`** matches the PR and satisfies cuDNN Frontend ≥0.1.11 and Dist-MoE ≥0.1.10,<0.2. |
| CUDA Python | Dist-MoE requires **≥13.1,<14**; its documented validated version is **13.4.1**. This package version is separate from the installed CUDA toolkit version. |
| Triton | Dist-MoE requires **≥3.8,<3.10**. Use a version in that range compatible with the chosen PyTorch build. |
| cuDNN Frontend | Build a pinned source revision containing PR #2767 (merged as `a872e7c`). The inspected local checkout is **1.34.0**, revision `3a3d08cb514109d0cd5e8dfc346594203b3a5f53`; qualify it separately from the PR's measured source. |
| cuDNN backend | PR tested **9.22**; production uses **`nvidia-cudnn-cu13==9.26.1.1`**. Use the production version for the TE baseline. CuTe MoK is a frontend CuTe implementation; its docs give no additional kernel-specific backend-version floor. The frontend extension still needs compatible cuDNN headers/libraries to build and import. |
| cuBLAS / cuBLASLt | Preserve production **`nvidia-cublas==13.6.3.23`**. Its TE grouped-tensor path needs cuBLASLt ≥13.3; the production notes document incorrect weight gradients with 13.5.1.27 and select 13.6.3.23 as the fix. |
| NCCL | **2.30.7** is the Dist-MoE validated version and a starting point for the CUDA-13.0 environment. NCCL EP documents ≥2.29, while its tested Python package 0.3.0 requires ≥2.32.3; the isolated NCCL EP and DeepEP environments use 2.32.7. Pin the EP/NCCL pair together. Latest DeepEP has a higher floor below. |
| Transformer Engine | Production uses **2.19.0+5e52befd plus local patches**. Rebuild those sources/patches for the host architecture and selected Torch/CUDA. Stock TE with the same version string does not reproduce the production overlap/stash implementation. |
| Build tools | Original MoK: C++20 compiler, GNU Make, Python headers, pinned ThunderKittens submodule. cuDNN Frontend metadata: CMake ≥3.26, nanobind ≥3.0.1,<4, setuptools ≥64, Linux Ninja 1.11.1.1. Dist-MoE: setuptools ≥77. |
| Driver | CUDA 13.x has a driver-family floor of **580**. Check the exact B300 driver against the selected toolkit/JIT requirements; PR used 580.159.03. |

This is a proposed common build target assembled from the intersecting requirements; validate imports, symmetric-memory communication, and forward/backward before benchmarking. Dist-MoE's own recorded stack uses CUDA 13.0.3.0, PyTorch 2.14.0+cu130, DSL **4.6.1**, CUDA Python 13.4.1, NCCL 2.30.7, and Python 3.12. Raising its DSL to 4.8.0 brings it into CuTe MoK's supported range.

The PR's measured stack was **Python 3.12.3, PyTorch 2.12.0a0 (nv26.05), CUDA 13.2, NCCL 2.30.4, cuDNN 9.22, DSL 4.8.0/cu13, TVM FFI 0.1.13**. It used NGC `26.05-py3`; these are reference versions for a local build, with no container required. Cursor was at **22fc95a**. The PR says its measured CuTe source preceded later host/communication changes; archive the corresponding harness/source provenance.

Keep backend environments separate where requirements diverge:

- **HybridEP baseline:** build pinned `4e890fd` plus the production overlay patch against the selected Torch/CUDA. The existing build script hardcodes `targets/sbsa-linux`; adapt that target path for an x86_64 host. Preserve its runtime `nvcc` access and cache configuration.
- **NCCL EP:** build the pinned `nccl-extensions` revision and its NCCL submodule, then the Python/TE adapter. Its standalone MPI benchmarks additionally need MPI. Verify which NCCL library the running process loads.
- **Latest DeepEP main (currently 2.6):** documented floors are **CUDA ≥13.1, NCCL ≥2.32.3, PyTorch ≥2.10, Python ≥3.10**, and a C++20 toolchain with `std::format`. Include its DeepJIT submodule. Use a separate environment with a matching CUDA/PyTorch build, or explicitly choose an older DeepEP v2 revision and record its requirements. Never replace the HybridEP installation in place.

After building, record `nvcc --version`, `torch.__version__`, `torch.version.cuda`, `torch.cuda.nccl.version()`, `torch.backends.cudnn.version()`, package versions, imported module paths, and actual mapped cuBLAS/cuDNN/NCCL libraries. Build original MoK with **`MOK_ARCH=SM103`** and `--no-build-isolation`; its setup checks that `nvcc` and `torch.version.cuda` match at major/minor granularity.

Sources: [PR environment](https://github.com/NVIDIA/cudnn-frontend/pull/2767), [CuTe MoK requirements](https://docs.nvidia.com/cudnn/latest/operations/MoeGroupedMatmul/cutemok), [Dist-MoE metadata](https://github.com/meta-pytorch/dist_moe/blob/aebc6d1170c1e41203c6a4339504acb2f0cbbf97/pyproject.toml), [Dist-MoE validated stack](https://github.com/meta-pytorch/dist_moe/blob/aebc6d1170c1e41203c6a4339504acb2f0cbbf97/README.md), [MoK build checks](https://github.com/cursor/mixture-of-kittens/blob/f3a8bd2432457c5a2a2ea13915f0dcd0224581e4/setup.py), [production overlays](repos/megatron-lm/production/overlays/README.md), [NCCL EP requirements](https://github.com/NVIDIA/nccl-extensions/tree/main/nccl_ep), [DeepEP requirements](https://github.com/deepseek-ai/DeepEP#requirements), [CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).

### 2. Correctness at the actual expert dimensions

- Start with seeded weights and inputs; a full checkpoint is unnecessary for the isolated layer benchmark.
- Compare forward and all gradients against a small explicit PyTorch reference using the same routes. Establish error tolerances by precision before performance sweeps; report max and relative errors.
- Cover empty experts, uneven loads, partial tiles, masked rows, repeated calls, gradient accumulation, and multiple forwards pending backward.
- Validate eager execution, CUDA-graph replay with changed routes, and save/recompute modes. Test capacity boundaries and capture failures as results.
- In the full wrapper, also check latent-projection, normalization, shared-expert, and router gradients.

### 3. Layer benchmark and memory sweep

Primary shape: `T=8,448, H=2,048, I=1,536, E=512, K=16`, EP16. Additional token counts: 2,048, 4,096, and 16,384. Start at EP8 if that is the available allocation, retaining 512 total experts; report it separately because experts/rank and topology differ.

Routing workloads:

- Balanced synthetic routes for a controlled baseline.
- Skewed routes producing approximately 1.5×, 2×, and 3× the balanced receive count on the busiest rank, plus one over-capacity case.
- Recorded routes and masks from representative 461B layers/steps, including high-imbalance layers. Replay identical inputs/routes across candidates.

| Backend family | Initial sweep |
|---|---|
| HybridEP / NCCL EP / DeepEP | Default and production settings first; forward/backward communication SM budgets; receive-capacity factors 1, 1.5, 2, 3; supported overlap modes |
| MoK / CuTe MoK | Minibatch 2,048 / 4,096 / 8,192; macrobatch 16,384 / 32,768 / 65,536 / 131,072 / 262,144; communication SM budgets; legal combinations only |
| Dist-MoE | Receive-capacity factors 1 / 1.5 / 2 / 3; minimum, intermediate, and full-save activation budgets; MXFP8 staged versus Mega; supported chunk controls |

Run defaults first, then focused sweeps around the best latency/memory points. Use the same total per-rank HBM budgets across backends. Test Dist-MoE host-backed VMM and production paged-stash offload in a separate memory-constrained series, recording host bytes and traffic.

MoK's macrobatch bounds routed activation working storage and determines replay work. Dist-MoE's public training path reserves receive-capacity-sized scratch; its save budget controls retained activations separately. Its internal activation-ring path is a future implementation experiment, outside this initial backend evaluation.

### 4. Integration and training-step measurements

- Integrate qualifying backends into a small stack with the production wrapper, padding, gradient accumulation, and graph schedule. Exercise overlapping forward/backward lifetimes to expose context-reuse and saved-state issues.
- Run a short checkpoint-based training comparison for the finalists, checking loss, gradient norms, and router statistics.
- Measure full 461B steps on the selected training allocation with the same global batch, TP/CP/PP/EP layout, optimizer, and data. Keep the production baseline's optimizations enabled; record any candidate-specific changes required for compatibility.
- Report each backend's best configuration within the same memory budget, alongside the controlled layer comparison. Include replay/offload time in step timing.

## Measurements and result format

For the 461B layer measurements, start with 20 warmup iterations and 100 measured forward/backward pairs, repeated three times. Increase warmup if compilation or allocation is still occurring. Use GPU timing and the slowest EP rank per sample; collect measurements outside the timed interval. Record cold initialization/compilation and graph-capture costs separately. The published Qwen reproduction uses phase 0's timing policy.

Collect:

- Complete routed-expert forward, backward, and combined latency; full MoE-wrapper latency; training-step time and valid tokens/s.
- Kernel count, host gaps, GPU/CPU synchronization, dispatch/combine traffic, compute/communication overlap, and recomputation work from representative profiler traces. Overlapping phase durations are diagnostic, not additive wall time.
- Peak allocated/reserved and device-used memory on every rank; communication buffers, retained activations, transient scratch, gradients, graph pools, and pinned-host allocations.
- Receive-count distribution, padded work, capacity overflows, replay frequency/cost, and worst-rank imbalance.
- Persistent memory across multiple live layers/microbatches; isolated single-layer peaks alone do not capture training retention.

Result rows:

`revision | backend | precision | topology/EP | T/valid T | routing | save/recompute policy | capacity/chunk settings | FWD/BWD p50/p95 | peak HBM/host | init/capture cost | error metrics | replay count`

Preserve raw timing samples, configurations, logs, and profiler traces. Investigate outliers and review anomalous or unfavorable measurements before publishing conclusions.

## First run and resource decisions

1. Reproduce the published Qwen3.5 CuTe MoK/Cursor MoK case and cross-check our common harness.
2. Reproduce the 461B BF16 HybridEP baseline.
3. Qualify NCCL EP and DeepEP with unchanged TE experts.
4. Qualify BF16 Dist-MoE, CuTe MoK, and compatible original MoK.
5. Sweep memory policies, then add MXFP8 staged/Mega comparisons.
6. Advance the best latency/memory candidates to stack and full-model trials.

Before scheduling GPU runs, confirm the current host allocation, GPU type/count, NVLink domain boundaries, and permitted host-memory budget. EP16 within one NVLink domain is the primary target; an EP16 group spanning network links is a separate experiment with its own backend support matrix. Select representative route traces/checkpoint inputs for the later phases.

## Implementation references

- [Dist-MoE](https://github.com/meta-pytorch/dist_moe), inspected at `aebc6d1170c1e41203c6a4339504acb2f0cbbf97`; [memory planner](https://github.com/meta-pytorch/dist_moe/blob/aebc6d1170c1e41203c6a4339504acb2f0cbbf97/docs/memory_planner.md).
- [HybridEP](https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep); [production build script](repos/megatron-lm/production/build_deepep_hybridep.sh).
- [NCCL EP](https://github.com/NVIDIA/nccl-extensions/tree/main/nccl_ep); [DeepEP](https://github.com/deepseek-ai/DeepEP).
- [cuDNN CuTe MoK](https://docs.nvidia.com/cudnn/latest/operations/MoeGroupedMatmul/cutemok); [initial integration PR](https://github.com/NVIDIA/cudnn-frontend/pull/2767).
- [Original MoK](https://github.com/cursor/mixture-of-kittens), previously inspected at `f3a8bd2432457c5a2a2ea13915f0dcd0224581e4`.
