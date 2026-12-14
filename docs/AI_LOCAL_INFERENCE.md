# AI-145,146,148: isolated engine cache and local inference workbench

trt_cache builds a TensorRT EP engine cache only from an already
verified static ONNX parity artifact with a passing TensorRT probe.
It requires installed CUDA, TensorRT Python bindings, ONNX Runtime
GPU providers and a device UUID. Cache identity binds exact ONNX,
source model, parity contract, precision, runtime and GPU identity.

    python -m eonmedimage.ai_pipeline.trt_cache parity-spec.json parity PARITY_SHA engines --max-cache-bytes BYTES

A cold and second session execute the same actual intensity probes;
the second uses a copy of the first engine directory. Both must pass
existing eager-logit tolerance, label agreement and actual provider
execution gates. Original cache bytes must remain unchanged across
the second session. The receipt records measured setup and execution
times, not proof of cache hits, standalone TensorRT engine portability
or speedup. Do not reuse across mismatched hardware/runtime. The
budget is a post-build disk gate, not a peak allocation bound.
GPU execution remains to be qualified on target hardware.

The unified local CLI has three explicit backends:

    python -m eonmedimage.ai_pipeline.local_inference run request.json evidence
    python -m eonmedimage.ai_pipeline.local_inference check request.json evidence EVIDENCE_SHA

Request schema eonmedimage.ai.local-inference.v1: image (absolute
local intensity path), image_sha256, backend, device, model, settings.
* torch-slab: model is an existing verified ensemble model entry
  (including the new HPC v2 final export); settings are roi_size,
  precision, overlap, batch_windows, slab_depth, scratch,
  max_disk_bytes, max_host_bytes, max_windows.
* ort-static: model has spec, parity, receipt_sha256; settings has
  scratch and cache (null or {root,receipt_sha256}). Exact qualified
  static patch shape required; no full-volume ORT accuracy claim.
  A cache is copied to temporary scratch, never modified in place.
* native-prompt: model has plan, sha256 for the existing native
  foundation prompt specification; settings is {}. Use the CLI
  fresh process as required by the SAM adapter.

Results are original reference-free evidence; check rederives
structural metrics without inference and verifies request identity.
A structural pass is not approval of anatomy. The loopback-only
Streamlit research workbench has whitelisted AI local inference and
AI check candidate actions, with existing explicit operator review.
There is no public HTTP listener, upload service or automatic medical
decision. No new model or data is downloaded. Existing frozen studies
use their pinned source; old model checkpoints are not migrated.
CPU CI exercises actual HPC v2 model/slab inference and hash/GUI
contracts; TensorRT cache fixtures are only inventory tests.
