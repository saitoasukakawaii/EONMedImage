# AI-141,142,144: HPC pipeline v2

The new partial_hpc_pipeline runner is a version-isolated extension
of partial_hpc v1. V1 source files and receipts remain unchanged.
Reuse the existing immutable partial_cache development cache.
Add execution fields nodes, ranks_per_node, prefetch_depth, async_copy,
max_host_batch_bytes and activation_checkpoint to the original HPC policy.
nodes*ranks_per_node must equal world_size; every node uses the same
rank count. CPU FP16 and async CUDA copy on CPU are rejected.

    python -m eonmedimage.ai_pipeline.partial_hpc_pipeline init dev.json declarations.json policy.json run
    torchrun --standalone --nproc-per-node=2 -m eonmedimage.ai_pipeline.partial_hpc_pipeline run run CONTRACT_SHA --max-epochs 1

For a real multinode allocation use torchrun with the approved
--nnodes, --nproc-per-node, --node-rank, --master-addr and --master-port
on all nodes. The source manifests, cache, code and output directory
must be visible at the same paths on a trusted shared filesystem.
No job submission or network configuration is inferred. Actual
host grouping and local rank layout are checked collectively.
Every rank validates frozen source/cache identity before training.
Runtime/hardware and logical layout must match on resume; host names
are not persisted. Do not run simultaneous jobs on one workspace.

One ordered worker prepares a whole hard-patch candidate pool.
The existing device copy stream is opt-in and requires pinned CUDA
memory. Candidate selection occurs after transfer using the same
frozen sampling order. Host batch budget applies per pool, not the
total allocator. Prefetch depth bounds queued pools. Optional
non-reentrant activation recomputation wraps the entire training
forward; teacher, mining and validation forwards do not recompute.
No claim of peak memory savings until measured on target hardware.

The runner uses DDP, not FSDP. Its schema is partial-hpc.v2 and
checkpoint/final receipts are distinct from v1. Only complete epochs
are resumed, with rank-zero publication and independent export check.
No existing checkpoint migration. CPU CI exercises two-rank Gloo,
prefetch, activation gradients and resume. Multinode NCCL,
pinned transfer and memory benefit remain untested on target GPUs.
