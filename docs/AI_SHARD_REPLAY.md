# AI-143: FSDP2 distributed-checkpoint replay probe

This is an isolated synthetic optimization and checkpoint verification,
not a production FSDP medical trainer. Uses torch.distributed.fsdp
fully_shard and distributed checkpoint get_state_dict/set_state_dict
for model and AdamW state. Requires a compatible local PyTorch version.

    torchrun --standalone --nproc-per-node=2 -m eonmedimage.ai_pipeline.shard_replay run spec.json replay
    python -m eonmedimage.ai_pipeline.shard_replay verify spec.json replay RESULT_SHA

Spec schema eonmedimage.ai.shard-replay.v1: mode (fsdp2_cuda or
ddp_cpu_control), world_size (2–8, single node), channels, patch_size,
seed, learning_rate. One synthetic update, sharded DCP save, an
uninterrupted next update and a restored next update are compared.
The fresh optimizer performs a synthetic materialization step before
loading state. The restored state and next step must match the saved
local model/optimizer state signatures exactly, including DTensor
placement metadata. The CUDA mode requires actual DTensor parameters
and a smaller local parameter count. No full model all-gather for
signature comparison. FSDP root grouping tests correctness, not
optimal sharding granularity. The fixed-size same-layout probe is not
a cross-world-size resharding test. Set CUBLAS_WORKSPACE_CONFIG for
deterministic CUDA as required by the installed runtime.

CPU CI exercises real two-rank Gloo DDP and DCP state replay. It
cannot qualify FSDP2 CUDA or estimate memory savings. The GPU probe
requires provisioned hardware and the matching torch runtime; no
fallback to CPU. Verify hashes the existing shards and checks
receipt arithmetic without launching optimization; hashes cannot
authenticate the original execution. Keep all receipts local.
References:
https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
https://docs.pytorch.org/docs/stable/distributed.checkpoint.html
