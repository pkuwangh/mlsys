# Nsight Systems traces and GPU metrics

[Runbook](README.md) · [Benchmark results](RESULTS.md)

`profile_moe.py --shape qwen235b` collects the aligned routed-only shape on
four B300 GPUs: 8192 tokens/rank, H=4096, I=1536, E=128, top-k=8, BF16,
balanced routing. `--shape original` retains the earlier I1024/E512/K10 random shape. It runs 100 warmup
pairs, then captures 20 forward/backward pairs with CUDA and NVTX tracing.
GPU metrics use Nsight Systems 2026.6.1's `gb11x` set at 10 kHz on all visible
GPUs: SM activity, Tensor Core activity, DRAM read/write throughput, clocks,
and PCIe traffic. The current node exposes 17 metrics; NVLink counters are
absent from the exported data.
CPU-sync comparison is enabled only for HybridEP.

Run from the repository root using the `mlsys-gpu` Python environment:

```bash
OUT="$PWD/mlsys/gpu/mega-moe/results/nsys-qwen235b-20261210"
python run_gpu.py --node umb-b300-dp-199 \
  --log-file "$OUT/preflight.log" \
  mlsys/gpu/mega-moe/profile_moe.py --check --output-dir "$OUT"

for backend in cutemok dist_moe hybridep nccl_ep deepep; do
  python run_gpu.py --node umb-b300-dp-199 \
    --log-file "$OUT/$backend-gpu-counts.log" \
    mlsys/gpu/mega-moe/profile_moe.py \
    --backend "$backend" --shape qwen235b --cuda-graph-pair --output-dir "$OUT"
done

python run_gpu.py --node umb-b300-dp-199 \
  --log-file "$OUT/nccl_ep-torch.log" \
  mlsys/gpu/mega-moe/profile_moe.py --backend nccl_ep \
  --shape qwen235b --cuda-graph-pair --expert-impl torch --compile-experts \
  --output-dir "$OUT"

# Matched eager controls: GPU counts, then CPU counts.
python run_gpu.py --node umb-b300-dp-199 \
  --log-file "$OUT/hybridep-eager.log" \
  mlsys/gpu/mega-moe/profile_moe.py \
  --backend hybridep --shape qwen235b --output-dir "$OUT"
python run_gpu.py --node umb-b300-dp-199 \
  --log-file "$OUT/hybridep-cpu-sync.log" \
  mlsys/gpu/mega-moe/profile_moe.py \
  --backend hybridep --shape qwen235b --cpu-sync --output-dir "$OUT"
```

The wrapper selects the existing backend environment, saves the exact command,
and writes a `.nsys-rep` and benchmark JSON for each run. Choose a new output
folder to repeat a collection; existing reports are protected from overwrite.
Profiler temporary files use node-local `/tmp`. `--capture-range-end=none`
lets all workers exit normally before Nsight finalizes the report. Reports
remain in the shared output folder. All ranks finish warmup before capture
starts. The `steady_state` NVTX ranges
end after the last backward pass; collection continues through result saving
and worker shutdown so all processes can flush their tracing buffers.

Open the reports in Nsight Systems. Each rank has a `moe/rankN/steady_state`
range with 20 `moe/pair` graph replays, or 20 `moe/forward` and
20 `moe/backward` ranges for eager controls. Graph captures use
`--cuda-graph-trace=node:nvtx-precapture` to retain construction-time stage labels. TE-based adapters also
label `moe/dispatch`, `moe/te_forward`, `moe/combine`, `moe/dispatch_grad`, and
`moe/combine_grad`. CUDA correlation connects CPU NVTX ranges to their GPU
kernels in eager mode. For graph replay, `analyze_trace.py` follows source graph
node IDs to construction-time NVTX labels; synchronized pair boundaries identify
the replay iteration because Nsight exports graph-node correlation IDs as zero. GPU metrics are device-wide samples. Per-pair benchmark barriers and
CUDA event synchronization are included in the capture; the timed operator
intervals follow the existing harness. Use the [unprofiled results](RESULTS.md) for latency comparisons.

To export and verify the traces on the login host (no GPU required):

```bash
NSYS=/home/scratch.svc_compute_arch/release/nsightSystems/linux-x86_64/rel/2026.6.1.137/bin/nsys
for report in "$OUT"/*.nsys-rep; do
  "$NSYS" export --type sqlite --output "${report%.nsys-rep}.sqlite" "$report"
done
python mlsys/gpu/mega-moe/inspect_trace.py "$OUT"/*.sqlite \
  --output "$OUT/trace-validation.json"
python mlsys/gpu/mega-moe/analyze_trace.py "$OUT"/*.sqlite \
  --output "$OUT/trace-breakdown.json"
```

The validation JSON records CUDA kernel counts per device, NVTX counts per
rank, metric sample counts inside the common steady-state interval, available
metric names, and Nsight diagnostics. The validator rejects CUDA flush/data-loss
warnings and capture-shutdown timeouts. Use the `steady_state` NVTX ranges to
select the measured workload, excluding result saving and worker teardown.

Completed December 9, 2026 on `umb-b300-dp-187`: all six reports passed
four-rank/20-pair coverage and four-device GPU metric checks, with no CUDA
flush/data-loss warnings or capture-shutdown timeouts. SM and Tensor activity
counters contain nonzero samples on every device. The
[report index](results/nsys-qwen-20261209/README.md) links the `.nsys-rep` files,
SQLite exports, benchmark metadata, and validation details. Initial capture
shutdown experiments are retained separately under `capture-shutdown-pilots/`.

[December 10 aligned captures](results/nsys-qwen235b-20261210/README.md) contain
six combined-graph configurations and two HybridEP eager sizing controls.
