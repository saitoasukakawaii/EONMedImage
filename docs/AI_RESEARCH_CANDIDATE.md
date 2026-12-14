# AI-136–140: matched native comparison and research candidate audit

The native foundation comparison uses two already executed
foundation_study runs. It does not launch inference or choose a
winner. Freeze one target reference ID, one test-only manifest and
the same native ROI and ordered positive/negative physical LPS clicks
for both models. SAM and VISTA can use different inference-grid
spacing, architecture and normalization; those differences are
reported and the result is not an isolated architecture ablation.

    python -m eonmedimage.ai_pipeline.foundation_compare comparison.json comparison-result.json

Schema eonmedimage.ai.foundation-comparison.v1: sam, vista (each
spec, run, result_sha256), min_groups, bootstrap_samples, seed.
Both studies are independently verified from original evidence.
Group-weighted paired Dice, HD95 and ASSD differences and percentile
bootstrap intervals are reported only with complete defined metric
coverage. Inference failures and undefined cases remain visible.
No held-out tuning, automatic selection or clinical claim.

    python -m eonmedimage.ai_pipeline.research_candidate candidate.json candidate-audit.json

Schema eonmedimage.ai.research-candidate.v1: gates
(min_world_size >= 2, min_scaling_efficiency, required_onnx_provider
cuda/tensorrt), stages (exact readiness, foundation_comparison,
gpu_scaling, onnx, propagation). Null explicitly means missing.
Readiness, foundation comparison and propagation entries have spec,
archive, sha256. GPU scaling has strong and weak arrays of
{path,sha256} actual CUDA benchmark receipts. ONNX has spec, run,
receipt_sha256. All declared multi-rank measurements must meet the
scaling efficiency floor; both scaling modes and actual GPU
execution are required. Hardware receipt fields are not independently
authenticated measurements of exclusive machine resources.

The foundation comparison must use the very same native studies as
readiness; the propagation test must use the same verified ensemble;
the ONNX checkpoint must belong to that independently evaluated
ensemble. Existing audit archives are pinned and recomputed without
training, inference or solver execution. Missing and negative
scientific results cannot pass. A candidate audit does not publish
a version or approve clinical use. It is not a substitute for
specialist-specific external multicenter accuracy: the actual
joint-detail specialist, complete CTA GPU training, pretrained
foundation weights, independent external cohort and real native FSI
studies still require provisioned data and server execution.

Suggested execution order on an approved local server: use the
previously frozen Graz execution plan for any missing stages, train
the specialist only from approved development data, run the native
foundation studies with matched image-only prompts, evaluate
independent held-out models and external site strata, execute and
retain reviewed native FSI pairs, then run the benchmark and ONNX
parity on actual GPU hardware. Recheck existing completed results;
never rerun them merely to produce another receipt. All artifacts
remain local. No server paths, patient IDs or raw results are uploaded.
