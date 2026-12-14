# AI-151–152: restricted FSDP2 development training and DDP contrast

The separate fsdp_development runner consumes a frozen HPC v2
development contract/cache without modifying its workspaces. This
first path intentionally restricts the execution policy: FP32, at least
two ranks, hard_pool=1, no activation checkpoint, no EMA, scratch or
full encoder transfer, no LoRA. FSDP2 requires actual CUDA; the CPU
DDP control does not qualify it.

    python -m eonmedimage.ai_pipeline.fsdp_development init spec.json run
    torchrun --standalone --nproc-per-node=2 -m eonmedimage.ai_pipeline.fsdp_development run run CONTRACT_SHA --max-epochs 1
    python -m eonmedimage.ai_pipeline.fsdp_development status run CONTRACT_SHA

Spec schema eonmedimage.ai.fsdp-development.v1: source (frozen HPC v2
workspace), contract_sha256, mode (ddp or fsdp2). All ranks verify
the shared source. Actual DCP model/AdamW shards are published per
completed epoch, with local state signatures checked on continuation.
A full CPU model snapshot per epoch supports an independently selected
best export (storage overhead is intentional). No full optimizer
gather or old checkpoint conversion. Root-level FSDP2 is a correctness
baseline, not an optimal fine-grained grouping. All ranks execute the
same validation forwards to preserve FSDP collectives. No clinical
qualification, GPU benefit or cross-world-size restore is claimed.

Compare two finished matched CUDA runs:
    python -m eonmedimage.ai_pipeline.fsdp_development compare ddp DDP_SHA fsdp FSDP_SHA

Requires identical source policy/runtime and actual optimizer update
counts; records training epoch elapsed and peak CUDA allocated bytes.
This is not isolated communication timing or a speedup guarantee.
CPU CI executes actual DDP/DCP training and resume on tiny synthetic
data. GPU FSDP2 remains to be run on provisioned hardware.
PyTorch reference: https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
