# AI-162: cross-world-size distributed checkpoint correctness probe

This new probe deliberately does not alter the existing same-layout
DCP medical training contract. It executes two bounded synthetic
phases in separate torchrun invocations. Source saves model and
AdamW states after one step, then computes the next step with a
fixed global sample sequence. Target initializes a fresh optimizer,
loads the DCP with a different world size, checks the restored
full model/optimizer exactly, then repeats the next global step.
The next step uses explicitly bounded numerical tolerances because
floating-point collective reduction order may differ.

Spec schema eonmedimage.ai.cross-rank-dcp.v1 fields: mode
(ddp_cpu_control or fsdp2_cuda), source_world, target_world,
global_batch (must divide both world sizes), channels (4–8),
patch_size (each axis 2–16), seed, learning_rate, atol, rtol.
Single-node only; CUDA mode requires at least two real GPUs in
each phase and actual DTensor parameter sharding.

    torchrun --standalone --nproc-per-node=2 -m eonmedimage.ai_pipeline.cross_rank_dcp save spec.json source
    torchrun --standalone --nproc-per-node=1 -m eonmedimage.ai_pipeline.cross_rank_dcp restore spec.json source SOURCE_SHA target
    python -m eonmedimage.ai_pipeline.cross_rank_dcp verify spec.json source SOURCE_SHA target TARGET_SHA

The commands above illustrate CPU DDP 2->1. For CUDA FSDP2 choose
different supported rank counts in the spec and launch matching
processes (e.g. 2->4); do not infer CUDA execution from CPU control.
All source DCP shards and full CPU oracle snapshots stay local.
Full optimizer snapshots are intentionally limited to this small
synthetic test, not a scalable medical checkpoint method. Replay
checks actual stored state tensors and source hashes without training.
CI exercises actual CPU DDP cross-rank replay; target FSDP2 CUDA and
production resume across rank counts still require separate validation.
No patient data, checkpoint migration, speedup or clinical claim.
