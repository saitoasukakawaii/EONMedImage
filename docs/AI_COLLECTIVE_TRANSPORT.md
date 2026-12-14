# AI-163: collective communication transport measurement

The new collective_transport microbenchmark executes actual
synchronous collectives on a frozen homogeneous torchrun layout.
It is independent of medical data, training weights and prior studies.

Spec schema eonmedimage.ai.collective-transport.v1: device (cpu/cuda),
nodes, ranks_per_node, world_size, dtype (fp32/fp16/bf16), operations
(all_reduce, all_gather, reduce_scatter), payload_elements (local chunk
sizes), warmup, repeats, max_buffer_bytes, timeout_s. CPU/Gloo uses FP32
all_reduce and all_gather only. CUDA/NCCL additionally permits
reduce_scatter and mixed precision subject to actual runtime support.
Use explicit approved resources and the existing HPC v2 rank layout.

    torchrun --standalone --nproc-per-node=2 -m eonmedimage.ai_pipeline.collective_transport run spec.json receipt.json
    python -m eonmedimage.ai_pipeline.collective_transport verify spec.json receipt.json SHA256

For each operation and size every rank records actual synchronized
wall time, with warmup excluded. The maximum rank time per repetition
is reduced to median and p95. Every iteration checks the actual tensor
values with exactly representable rank-dependent inputs. No fake GPU
measurements or device fallback. Logical GB/s divides logical bytes
by latency. Conventional bus GB/s multiplies logical bandwidth by
2(N-1)/N for all-reduce or (N-1)/N for all-gather/reduce-scatter.
These factors normalize work, not measured network link utilization.

This is isolated blocking collective transport, not NCCL kernel
profiling, exposed communication time, DDP overlap or a claim of
FSDP memory savings. Buffer budget is a conservative tensor estimate,
not peak allocator usage. Keep receipts local; verify recomputes
statistics without launching communication. CPU CI exercises actual
two-rank Gloo operations. Multi-node GPU performance requires actual
target cluster measurements.
