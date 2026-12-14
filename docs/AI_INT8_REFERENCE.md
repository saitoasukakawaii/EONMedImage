# AI-164: static INT8 QDQ calibration and independent reference scoring

Run a signed INT8 QDQ CPU ONNX experiment from an already passing
FP32 CPU ONNX parity result. The calibration manifest is development
only (train/validation). Test manifest is test-only and group/content
separated from both development and calibration. Existing parity
probes must be exact members of the calibration image pool. Calibration
does not read references. The final test reference is accessed only
after both sessions have written raw logits. The operator must declare
the exhaustive reference label IDs; do not declare unknown anatomy
negative. Same-image detection is not patient identity authentication.

    python -m eonmedimage.ai_pipeline.int8_reference run spec.json int8-result
    python -m eonmedimage.ai_pipeline.int8_reference verify spec.json int8-result RECEIPT_SHA

Schema eonmedimage.ai.int8-reference.v1 fields: parity_spec, parity_run,
parity_sha256, calibration_manifest, test_manifest, exhaustive_labels,
min_positive_groups, min_dice, max_dice_drop, max_absent_fp_increase,
min_label_agreement, max_logit_bytes, threads. All inputs must have the
static patch shape used by the ONNX artifact. Use representative
development-only probes and fix justified thresholds before evaluation.

Actual ORT quantize_static uses MinMax calibration, signed symmetric
QDQ, per-channel INT8 Conv weights. The graph check requires at least
one Conv with dequantized signed INT8 weights and activation QDQ.
Not all operators are quantized. Both CPU sessions run with one
calibration warmup; reported test session wall times are descriptive,
not robust speedup benchmarks. Raw finite FP32 logits for both graphs
are retained. Per-case positive-reference Dice floor and allowed Dice
drop, absent-reference false-positive increase, and positive patient
group coverage are checked. Overall voxel agreement is not a substitute
for class accuracy. Verify hashes all artifacts and recomputes graph,
provider and reference metrics without rerunning inference.

This is a CPU QDQ static patch comparison. It is not TensorRT INT8
execution, a proof that every operator executes at INT8 precision,
whole-CTA clinical validation, or a release gate. Actual GPU engine
precision and performance require target-hardware validation.
See https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
All data and results stay local.
