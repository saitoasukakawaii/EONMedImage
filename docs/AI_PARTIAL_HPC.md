# AI-121–124: partial-label HPC development runner

A new, versioned runner combines the existing partial-label model,
EMA, geometry loss, mmap patch sampling and DDP. Old v1/v2 files and
checkpoint contracts are unchanged.

    python -m eonmedimage.ai_pipeline.partial_hpc cache development.json declaration.json cache --max-bytes BYTES --max-case-voxels VOXELS
    python -m eonmedimage.ai_pipeline.partial_hpc init development.json declaration.json policy.json run
    torchrun --standalone --nproc-per-node=2 -m eonmedimage.ai_pipeline.partial_hpc run run CONTRACT_SHA --max-epochs 2
    python -m eonmedimage.ai_pipeline.partial_hpc status run CONTRACT_SHA

Use explicit policy keys training (complete v2 policy), execution
(device cpu/cuda, world_size, precision fp32/bf16/fp16, hard_pool,
timeout_s), cache (absolute path), cache_sha256 (printed by cache).
The example torchrun rank count is illustrative; actual approved
resources must match the policy. CPU FP16 is rejected. CUDA BF16
requires hardware support. Set CUBLAS_WORKSPACE_CONFIG when required
by deterministic CUDA algorithms. FP16 uses a checkpointed GradScaler;
nonfinite gradients fail closed rather than silently skipping steps.

Cache contains only the exact approved development cohort, including
explicitly supervised negative crops. It verifies source and cache
hashes before training; initial cache creation decodes full cases.
Each rank maps read-only arrays, with bounded class index and patch
reads. Cache and source must remain immutable during execution.
hard_pool=1 is ordinary patch sampling; larger values draw a frozen
number of candidates from the current training case and retain the
largest common marginal CE. No validation labels drive hard mining.

Single-node ranks use disjoint shuffled case shards, requiring
divisible training case count (no padded duplicates or dropped cases).
Each rank selects the same number of patches per case. Uninformative
patches contribute zero and active-rank normalization compensates for
DDP averaging; all-inactive steps are skipped on every rank. EMA,
geometry and intensity perturbations remain explicit. Only rank zero
evaluates fixed validation patches and writes checkpoint/receipt
chains. The best student is exported with merged LoRA weights. Restart
requires matching runtime, world size, precision, cache, code and
complete prior epochs. Interrupted incomplete epochs may be repeated,
not completed ones. No mid-epoch resume, multi-node DDP or automatic
job submission. A rank failure may terminate the process group; never
steal a surviving lock. Cache budget does not bound all GPU memory.

CI includes actual CPU BF16 and two-rank Gloo optimization and restart.
CUDA FP16/BF16/NCCL, throughput gains and large CTA memory use require
actual target-server verification. No medical accuracy or clinical
approval is claimed. HPC final receipts use a distinct schema; use
explicit compatibility verification before downstream evaluation.
