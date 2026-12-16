# Environment setup and backend details

[Runbook](README.md) · [Results](RESULTS.md)

Run installation commands from the repository root after activating
`mlsys-gpu`. Skip clones and builds already completed. The cuDNN Frontend
checkout at `mlsys/gpu/backends/cudnn-frontend` is installed editable.
Use the GPU node for imports and correctness checks; GPU execution commands
are in the runbook.

## Base environment and cuDNN

Checks imports, GPU count/architecture and the CuTe MoK DSL version gate; records
NVLink topology, driver, compiler, package versions, loaded library paths, and
cuDNN source revision/local changes. Confirm that `cudnn_path` points into your
editable checkout and the topology shows the expected NVLink connections.

The shared environment inspected on December 8, 2026 has Python 3.12.16,
PyTorch **2.14.0+cu132**, nvcc **13.2.86**, CuTe DSL **4.9.0**, and TVM FFI
**0.1.16**. These meet CuTe MoK's declared version floors. Dist-MoE's inspected
metadata caps DSL at 4.8.0; use the separate environment described below.

Run this check on the GPU node: the editable extension imports successfully on
`umb-b300-dp-187` (glibc 2.39). The development host's glibc 2.28 is too old for this
extension. First imports on the original node took minutes; the check prints progress and
can dump a stalled import's stack with `--import-timeout 120`.

## Dist-MoE and matched cuDNN environment

The second implementation is Meta/PyTorch **Dist-MoE's BF16 training pipeline**.
Use `bench_dist_moe.py` for its public `routed_experts()` operator and autograd.
Both benchmarks generate the same input, routes, gate/up/down weights and output
gradients from seed 42. Compare with `bench_cutemok.py --no-shared-expert`:
H=4096, I=1024, E=512, K=10, EP4, BF16. Router logits/top-k generation is outside
timing; dispatch, expert computation, combine and backward are inside timing.

Dist-MoE requires Python 3.11–3.12, PyTorch >=2.14, Triton >=3.8,<3.10,
CuTe DSL >=4.6.0.dev0,<=4.8.0 with CUDA 13 support, cuda-python >=13.1,<14,
and TVM FFI >=0.1.10,<0.2. Its dependency cap needs a separate environment
from the existing DSL 4.9.0 installation. From the repository root:

```bash
git clone https://github.com/meta-pytorch/dist_moe.git mlsys/gpu/backends/dist-moe
git -C mlsys/gpu/backends/dist-moe checkout aebc6d1170c1e41203c6a4339504acb2f0cbbf97
/home/scratch.haowan_gpu/micromamba/envs/mlsys-gpu/bin/python -m venv \
  --system-site-packages mlsys/gpu/mega-moe/.venv-dist-moe
mlsys/gpu/mega-moe/.venv-dist-moe/bin/python -m pip install \
  'nvidia-cutlass-dsl[cu13]==4.8.0' -e ./mlsys/gpu/backends/dist-moe --no-build-isolation
```

This reuses the installed PyTorch/CUDA packages and overlays DSL 4.8.0 locally.

Dist-MoE reserves scratch and saved activations at 1.5 times balanced routing
by default. `--save-factor 0` selects recomputation. The JSON records the exact
memory plan and receive counts, context setup and first forward/backward time,
peak allocated/reserved memory, package/source versions and every timed sample.
Both scripts summarize the median of the slowest rank per iteration. Run them
sequentially so the four GPUs are dedicated to each measurement.

## HybridEP + Transformer Engine

`bench_hybridep.py` uses HybridEP dispatch/combine and TE's
`GroupedLinear → ScaledSwiGLU → GroupedLinear` operation sequence. BF16,
routed-only Qwen dimensions, synthetic inputs/weights and eager timing match
the comparison above. TE applies the router weight inside SwiGLU before FC2.
The adapter computes input, router-score and all expert-weight gradients.
Weights use TE's packed `GroupedTensor` path with
`NVTE_GROUPED_LINEAR_SINGLE_PARAM=1`: Qwen on EP4 has 128 local experts,
exceeding the separate-weight grouped GEMM path's 64-tensor limit.

Build in a separate environment from the repository root:

```bash
git clone --branch hybrid-ep https://github.com/deepseek-ai/DeepEP.git \
  mlsys/gpu/backends/DeepEP-hybridep
git -C mlsys/gpu/backends/DeepEP-hybridep checkout 4e890fd19a3a52f23cc7bd38a0d9b0b1276f70d6
/home/scratch.haowan_gpu/micromamba/envs/mlsys-gpu/bin/python -m venv \
  --system-site-packages mlsys/gpu/mega-moe/.venv-hybridep
mlsys/gpu/mega-moe/.venv-hybridep/bin/python -m pip install --no-deps \
  -r mlsys/gpu/mega-moe/requirements-hybridep-runtime.txt
mlsys/gpu/mega-moe/.venv-hybridep/bin/python mlsys/gpu/mega-moe/build_te.py
mlsys/gpu/mega-moe/.venv-hybridep/bin/python mlsys/gpu/mega-moe/build_hybridep.py
```

Skip clone/build steps already completed. `--no-deps` preserves the installed
PyTorch 2.14.0+cu132 while selecting the fixed cuBLAS runtime documented by the
461B production checkout. Both builders use the base environment's CUDA 13.2
toolkit and target SM103. HybridEP is built for a single NVLink domain.
The benchmark uses the public TE release and stock pinned HybridEP sources.

Defaults: 48 communication SMs, 32 preprocessing SMs, fused permutation,
256-row expert alignment, receive capacity factor 1.5. Metadata is rebuilt
each forward; only its matching backward reuses the handle. Receive counts
stay on the GPU for TE, and overflow flags are checked outside timing.
This isolated layer retains activations and computes weight gradients during
backward. The 461B stack's delayed-weight-gradient overlap and paged stash
are separate integration work.

## NCCL EP + Transformer Engine

`bench_nccl_ep.py` uses the shared TE benchmark harness with NCCL EP's
high-throughput dispatch/combine in expert-major layout. TE's packed weights,
ScaledSwiGLU, GPU expert counts, synthetic tensors, and timing match HybridEP.
The default communication budget is 48 SMs, with 256-row expert alignment and
receive capacity factor 1.5. Overflow traps rather than dropping tokens.
Routing storage is allocated during setup and `handle.update` rebuilds routing
inside every timed forward. The context supports one live forward/backward pair.

Install the NCCL EP wheels in a separate environment, after setting up the TE
overlay above. Run these commands from the repository root:

```bash
/home/scratch.haowan_gpu/micromamba/envs/mlsys-gpu/bin/python -m venv \
  --system-site-packages mlsys/gpu/mega-moe/.venv-nccl-ep
mlsys/gpu/mega-moe/.venv-nccl-ep/bin/python -m pip install --no-deps \
  -r mlsys/gpu/mega-moe/requirements-nccl-ep.txt
```

The tested wheels are `nccl-extensions==0.3.0`, `nccl4py==0.7.0`,
`nvidia-nccl-cu13==2.32.7`, and `cuda-core==1.0.0`. The package requires
NCCL >=2.32.3, higher than the NCCL EP README's 2.29+ minimum. CUDA-core 1.0
works with our CUDA Python 13.2 bindings; 1.3.1 requires bindings >=13.5.
CUDA toolkit 13.2.86, PyTorch 2.14.0+cu132 and DSL 4.9.0 come from `mlsys-gpu`.
The launcher reuses TE 2.19.0, cuBLAS 13.6.3.23 and cuDNN 9.26.1.1 from
`.venv-hybridep`, and selects the new NCCL before importing Torch.
The base environment retains NCCL 2.30.7. `ncclGetVersion` and loaded-library
paths verify runtime NCCL 2.32.7; Torch's NCCL version helper reports its
build-time 2.30.7. NCCL EP JIT cubins go in `.nccl-ep-cache/`.


## DeepEP v2 + Transformer Engine

`bench_deepep.py` uses DeepEP 2.6.0 expanded dispatch/combine with the same
packed TE experts, BF16 precision, 256-row expert alignment, and 48 communication
SMs. Each forward makes a fresh routing decision; its backward reuses only the
matching handle. DeepEP produces actual expert counts on GPU; the adapter pads
and converts those counts to int64 for TE. Dispatch zeroes alignment gaps.
Communication completes through GPU stream ordering before expert computation.

This runbook targets one NVLink domain. `deepep_runtime.py` sets
`EP_DISABLE_GIN=1`; the adapter checks that the physical RDMA domain count is
one. Default GIN initialization failed on this node with
`NET/IB/GIN: allgather failed` before any MoE work. The NVLink-only option is
provided by DeepEP; its source remains unmodified.

DeepEP defaults to exact CPU-count sizing upstream; our benchmark selects it
with `--cpu-sync`, matching the other adapters' CLI. Without that flag, DeepEP
allocates expanded outputs for its native worst case:

```text
align_256(EP * tokens_per_rank * min(topk, local_experts)
          + 255 * local_experts)
```

For Qwen EP4 this is 360,448 rows/rank. CPU sync sizes to the actual padded
98,304 rows/rank. `--capacity-factor` has no effect on DeepEP's native sizing.
HybridEP/NCCL EP's earlier GPU-count runs used a 122,880-row capacity.

Set up from the repository root, after building the TE overlay above:

```bash
git clone --recurse-submodules https://github.com/deepseek-ai/DeepEP.git \
  mlsys/gpu/backends/DeepEP-v2
git -C mlsys/gpu/backends/DeepEP-v2 checkout 091d508330867de3e77c00c2c1afda14bb6e1219
git -C mlsys/gpu/backends/DeepEP-v2 submodule update --init --recursive
/home/scratch.haowan_gpu/micromamba/envs/mlsys-gpu/bin/python -m venv \
  --system-site-packages mlsys/gpu/mega-moe/.venv-deepep
mlsys/gpu/mega-moe/.venv-deepep/bin/python -m pip install --no-deps \
  -r mlsys/gpu/mega-moe/requirements-deepep.txt
mlsys/gpu/mega-moe/.venv-deepep/bin/python mlsys/gpu/mega-moe/build_deepep.py
```

Pinned DeepJIT submodule: `18fe520b0473fc45d32d2f0e86923da707de19ab`.
The host extension builds with GCC 14.3/C++20, CUDA 13.2.86 and NCCL 2.32.7.
`EP_NUM_TOPK_IDX_BITS=32` matches the other benchmarks' routing dtype.
DeepJIT needs elfutils development headers (`elfutils/libdwfl.h`, `gelf.h`,
`libelf.h`, `dwarf.h`). The builder copies these from `/usr/include` into the
venv's `build-include/` so the conda compiler can see them without mixing host
libc headers into its sysroot. The successful build took about 54 seconds.
GPU kernels compile at runtime into `.deepep-cache/`.


## CPU-count sizing comparison

Both `bench_hybridep.py` and `bench_nccl_ep.py` accept `--cpu-sync`.
Omitting the flag keeps fixed-capacity, GPU-count execution.

- HybridEP: `non_blocking=False`, with no supplied receive-row count. Its
  preprocessing writes pinned host counts, synchronizes, and sizes the
  permuted receive tensors. The adapter copies the padded counts back to GPU
  for the same packed TE GEMM path. Matching backward calls reuse that size.
- NCCL EP: `max_recv_tokens_per_rank=0` selects HT eager sizing. Each forward
  updates routing, reads `recv_total_counter.item()`, and allocates tensors
  for that padded count. Backward reuses the forward tensor's row count.

Both modes retain 256-row alignment and the same expert computation. CPU
sizing ignores `--capacity-factor`; it allocates from current routing counts.
The CUDA event interval includes the GPU idle time while the host reads counts
and submits subsequent work. This compares the libraries' native sizing modes,
including their buffer and kernel-path changes.


## cuDNN correctness and benchmark behavior

This runs the checkout's `test_forward_backward[bf16]` and
`test_forward_backward[no_shared_expert]` against its PyTorch reference. It uses
H=1024, I=512, four experts per rank, top-k=4, and 1024 tokens per rank. Checks
cover output, input/router gradients, and expert weight gradients, with upstream
BF16 tolerances: maximum absolute error ≤0.5 and relative L1 error ≤0.01.
Expect **two passed tests on each rank**; skips fail this wrapper. Compilation
happens on the first use. The wrapper disables pytest's unrelated plugins and
repository-wide conftest so torchrun owns the four processes directly.

Defaults: H=4096, I=1024, **512 global routed experts**, top-k=10, BF16,
**128 routed experts per GPU**. Includes an ungated shared SwiGLU expert with
the same H/I; use `--no-shared-expert` for the routed path alone. Routing is
seeded Gaussian logits followed by top-k and softmax. This benchmarks the MoE
operator; the router projection, attention, and optimizer are outside the timed
work. `--help` lists all dimensions and communication/batch tuning knobs.
Before compilation, the script counts these fixed routes and sizes the schedule
to include each expert's 256-row padding. This setup is outside timing and is
recorded in JSON; it prevents schedule overflow at small token counts.

The script checks finite outputs/gradients during warmup, then times **eager full
forward and backward operator calls** with CUDA events. Timings include dispatch,
scheduling, expert compute, combine, and epilogues. Compilation/preparation is
reported separately. Each sample uses the slowest rank; JSON retains every
rank's raw samples and reports their median. No CUDA graph is used.

Memory results include per-rank PyTorch peak allocated/reserved bytes during the
measurement and device free/total bytes afterward. PyTorch allocator counters
exclude external allocations such as symmetric-memory buffers; device free
memory includes other processes and is a post-run snapshot. The saved forward
context and backward gradients remain live during their measured calls.

[PR #2767](https://github.com/NVIDIA/cudnn-frontend/pull/2767) supplies the Qwen
H/I/E/K reference. Its published EP8 GB300 numbers time the megakernels; our EP4
B300 eager operator timings have a different scope. Add kernel-only/CUDA-graph
measurements and original MoK after these checks pass.
