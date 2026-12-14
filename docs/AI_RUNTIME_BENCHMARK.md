# AI-131–134: measured synthetic training runtime and prefetch

This benchmark actually optimizes a small DissectionNet with synthetic
patches and fully exhaustive marginal CE. It does not measure full
CTA training, EMA, mesh generation or clinical accuracy. No existing
training contract, checkpoint, data cache or result is altered.

    python -m eonmedimage.ai_pipeline.runtime_benchmark run spec.json cpu-or-single-gpu.json
    torchrun --standalone --nproc-per-node=2 -m eonmedimage.ai_pipeline.runtime_benchmark run spec-2.json two-ranks.json
    python -m eonmedimage.ai_pipeline.runtime_benchmark compare entries.json scaling.json

Spec schema eonmedimage.ai.runtime-benchmark.v1 with scaling (strong
or weak), device (cpu/cuda), world_size, precision (fp32/bf16/fp16),
compile (none/inductor/eager), channels, patch_size, batch,
warmup_steps, measured_steps, seed, learning_rate, prefetch_depth,
async_copy, max_host_batch_bytes. Strong scaling fixes the global
batch and exact synthetic sample IDs at each step; weak scaling
fixes the local batch. In the latter case the global sample count
changes. Do not compare strong and weak modes directly.
Compile is single-rank only; eager backend is only a compile API
smoke check, not an optimized compiler. Inductor requires a compatible
local toolchain. No fallback or package download is performed.

Warmup and timed phases are separate. Timed wall time includes
synthetic data generation, host/device transfer, forward, backward,
optimizer and finite checks. CUDA synchronizes before/after the
timed phase. The maximum elapsed time across ranks is used. Each
rank reports actual peak CUDA allocated/reserved bytes after warmup
reset, not total card memory or process-wide peak. Report compile
warmup separately. Use an otherwise idle node; rank/hardware receipts
are not proof of exclusive allocation or network topology.

ordered_batches provides one-worker bounded in-order prefetch.
max_host_batch_bytes is checked per materialized batch, not a total
RAM limit. async_copy requires CUDA pinned memory and uses a separate
stream/event. This primitive is exercised by the benchmark, not yet
inserted into the frozen partial_hpc training loop. Copy and compute
overlap must be measured on target hardware.

Comparison takes a JSON array of {path,sha256} receipts, with unique
world sizes including one rank. Identical workload/policy except rank
count, code and hardware metadata are required. Report throughput
speedup and efficiency relative to rank count. Recheck actual elapsed
and sample count arithmetic; no measurement is inferred. CI runs
single CPU, two-rank Gloo, and torch.compile eager API smoke.
Real GPU memory, NCCL scaling, asynchronous transfer and Inductor
benefit must be measured on the actual server. Keep results local.
