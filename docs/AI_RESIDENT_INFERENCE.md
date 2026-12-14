# AI-166: bounded resident inference batches and model identity replay

The resident runner executes a frozen sequence of local Torch slab
requests on one explicitly chosen device. It uses an LRU of verified
DissectionNet weights with both resident model count and live
parameter/buffer byte limits. Candidate arrays and slab scratch retain
the original per-request budgets. The weight limit is not a CUDA
allocator, activation or system RAM limit. No concurrent inference,
HTTP listener or automatic backend fallback.

    python -m eonmedimage.ai_pipeline.resident_inference init spec.json batch
    python -m eonmedimage.ai_pipeline.resident_inference run batch CONTRACT_SHA --max-jobs 8
    python -m eonmedimage.ai_pipeline.resident_inference status batch CONTRACT_SHA

Spec schema eonmedimage.ai.resident-inference.v1: device (canonical
cpu or cuda:N), max_resident_models (1–8), max_resident_bytes, jobs
(ordered list of {id,request,request_sha256}; absolute local paths).
All requests use the existing torch-slab schema and declared device.
The existing final training receipt and weights are independently
verified on a load and hashed again when reused. LRU eviction only
removes live model references; CUDA caching allocator memory may
remain reserved. Load/hit/eviction counts are invocation-specific,
not measured GPU speedup. Completed job packs are reused without
inference. Errors are retained and stop the current invocation; a
failed job is never automatically retried. A stale process lock
requires operator investigation. No background process is created.

The original local inference checker now also binds stored run model
metadata to the actual requested training or ONNX receipt. This
closes a request/model identity gap. Previously verified evidence
can be audited without inference if its model inputs are available;
old pinned research workflows retain their original source versions.

CPU CI trains a small existing HPC v2 fixture once, executes two
slab requests with one weight load, rechecks completed jobs, and
rejects forged model identity. GPU residency performance, multi-GPU
serving, actual clinical accuracy and release readiness remain open.
