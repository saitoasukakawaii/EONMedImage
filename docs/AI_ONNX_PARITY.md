# AI-135: ONNX and TensorRT provider parity

Export a verified existing v1/v2/HPC DissectionNet checkpoint to a
static FP32 [1,1,X,Y,Z] -> [1,7,X,Y,Z] ONNX patch. Use a trusted
local runtime and explicitly provision onnx/onnxruntime. GPU providers
require compatible CUDA/TensorRT installations. No downloads occur.

    python -m eonmedimage.ai_pipeline.onnx_parity run spec.json export
    python -m eonmedimage.ai_pipeline.onnx_parity verify spec.json export RECEIPT_SHA

Spec schema eonmedimage.ai.onnx-parity.v1 contains model (existing
ensemble model entry), patch_size, opset (17–20), provider
(cpu/cuda/tensorrt), device_id, allow_cpu_nodes, trt_fp16, threads,
probes (named local intensity-only patch files, each path and sha256),
max_logit_bytes, atol, rtol, min_label_agreement. All probe shapes must
match the static export shape; use explicit representative patches,
not labels or tuned test thresholds. The CPU eager reference uses
the exact verified model weights and frozen training normalization.

TensorRT explicitly includes CUDA as an allowed fallback provider;
CPU nodes are only allowed by explicit policy. ORT profile node
events must demonstrate actual execution of the requested primary
provider; merely registering it does not pass. If no TensorRT
subgraph ran, the gate fails. Preserve only provider event records,
not arbitrary runtime paths. Profile counts are not throughput.

Both eager and ORT raw FP32 logits are archived locally, compared
with elementwise tolerances and argmax agreement. Numerical failure
is retained. Verify checks ONNX ABI, pinned assets, model contract
and recomputes errors from saved logits without running inference.
A matching artifact hash does not authenticate the original runtime.
No dynamic shape, INT8, standalone serialized TensorRT engine,
full-volume equivalence or measured GPU acceleration claim.

References for runtime API:
https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html
https://onnxruntime.ai/docs/api/python/api_summary.html
https://docs.pytorch.org/docs/stable/onnx.html

CI performs an actual small CPU ONNX export and ORT forward, and
checks provider-profile rejection using fixtures. Real TensorRT and
CUDA provider execution require the target server.
