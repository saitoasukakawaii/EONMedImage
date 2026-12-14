---
name: eonmedimage-ai
description: Runs explicitly configured local research segmentation and independent evidence checks; never for autonomous diagnosis or clinical deployment.
---
# EONMedImage AI
Use only with operator-provided local input, a reviewed model configuration,
trusted pinned weights and an isolated runtime. Do not select labels,
credentials, patient-specific settings or a model on the user's behalf.
Do not upload any images, masks, hashes, logs or evidence packs.
Run:
- python -m eonmedimage.ai_pipeline inventory MODEL_DIRECTORY
- python -m eonmedimage.ai_pipeline predict INPUT SPEC_JSON EVIDENCE_DIR --device cpu
- python -m eonmedimage.ai_pipeline check EVIDENCE_DIR

The predict command writes local evidence; check recomputes the metrics.
A structural pass is not model accuracy. Review is a separate operator action;
never set --approve autonomously. See docs/AI_01_15.md.

## Formal research study continuation
For a pre-existing operator-approved frozen Graz protocol, use the
local stage plan and independent verify-only audit described in
docs/AI_FULL_STUDY_EXECUTION.md. For already submitted Slurm jobs,
follow docs/AI_GRAZ_SLURM_AUDIT.md to register operator-reported IDs
and reconcile a local accounting snapshot with checked artifacts.
Never treat an exit code or missing job as permission to submit,
retry, steal a lock or claim accuracy. Do not launch new experiments
or choose GPU resource budgets autonomously. Keep all receipts local.

## Paired original-grid diagnostics
For completed frozen local cohorts, use docs/AI_NATIVE_PAIR.md to archive
and independently recheck per-label confusion, surface distances,
voxel-skeleton overlap and disagreement. Never hide missing cases,
reinterpret disagreement as calibrated uncertainty or treat the report
as anatomy review or a downstream simulation qualification.

## Reviewed downstream sensitivity
Only for an operator-supplied, explicitly reviewed full-label pair with
existing handoffs and optional native executions, use the read-only
audit in docs/AI_REVIEWED_DOWNSTREAM_AUDIT.md. A two-label TL/FL prediction
does not authorize flap, tear or wall inference. Never run a solver or
approve clinical use through this audit.

## Interactive candidates
For explicitly supplied LPS points, ROI, trusted local model and resource
budgets, see docs/AI_INTERACTIVE.md. Never invent prompts, automatically
approve outputs or use clicked voxels as independent accuracy evidence.
The catalog lists capabilities only; it does not select or download models.

## Dissection annotations and candidate geometry
Use the unified dissection-research entrypoint and
docs/AI_DISSECTION_RESEARCH.md for explicit reviewed annotation
coverage and unreviewed geometric candidate diagnostics. Never infer
confirmed absence from missing labels. Flap gap and tear contact
candidates are not proven anatomy. Wall/thrombus masks must be supplied
explicitly. Keep all local reports and identifiers private.

## Partial-label development training
For operator-approved development-only data, annotation declarations,
training budgets and trusted compatible encoder weights, see
docs/AI_PARTIAL_TRAINING.md. Unknown structures are not background.
Do not train on held-out cases, choose patient settings autonomously,
or claim accuracy from a development receipt. No automatic download.

## Native foundation point candidates
Use docs/AI_FOUNDATION_NATIVE.md only with explicitly provisioned
trusted local weights, runtime, normalization, physical ROI and prompts.
Do not manufacture clicks from reference labels or equate a native
forward with pretrained accuracy or anatomy approval.

## Independent model ensemble
For operator-frozen compatible training runs and separate exhaustively
annotated calibration and test cohorts, see docs/AI_DISSECTION_ENSEMBLE.md.
Keep abstentions and failed cases; no test tuning or clinical confidence
claim. Never upload data, weights, local reports or identities.

## Frozen native weight qualification and development ablations
See docs/AI_QUALIFICATION_ABLATION.md. Require explicitly supplied
trusted weights, image-only prompts and approved study protocol.
Do not download assets, synthesize prompts from references, silently
rerun failed experiments or claim full GPU/clinical validation.

## Thin structures and pseudo-label development
See docs/AI_THIN_INSTANCES.md for candidate-derived physical ROIs,
exhaustive-reference instance matching and partial-label-aware pseudo
supervision. Never infer exhaustive tears from lumen-only annotations
or treat teacher confidence as reviewed anatomy.

## Site stratification and geometry objectives
See docs/AI_SITE_GEOMETRY_LOSS.md. Keep failed case scores and
patient-group coverage visible. Physical voxel proxy losses are not
differentiable mesh reconstruction or clinical/solver qualification.

## Resumable partial-label development training
See docs/AI_PARTIAL_RESUME.md for explicit v2 policies, EMA and physical
geometry objectives. Use only approved development patients and local
resources. Preserve complete epochs and never steal locks; unknown
structures and teacher confidence are not verified labels.

## Matched v2 ablations
See docs/AI_RESUME_ABLATION.md for operator-approved resources and
bounded resumable arms. Never submit jobs or remove locks autonomously;
compare common development objectives separately from held-out accuracy.

## High-resolution development crops
See docs/AI_DETAIL_DEVELOPMENT.md. Freeze image-only candidate regions
before loading reference masks, retain explicit negatives and preserve
patient groups. Do not extend regions using references or treat finer
interpolation as newly acquired anatomical resolution.

## Research-readiness audit
See docs/AI_RESEARCH_READINESS.md for explicit existing study stages.
Missing data never passes. Verify stored native predictions and
histories, not a scheduler exit or fabricated receipt. No inference,
solver run, release publication or clinical approval through this audit.

## Partial-label HPC development
See docs/AI_PARTIAL_HPC.md for operator-approved cache, precision and
single-node rank settings. Preserve frozen epochs and never assume CPU
DDP tests establish CUDA throughput or clinical performance.

## Domain adaptation and bounded window inference
See docs/AI_CORAL_DISK.md. Keep target development patients separate
from held-out evaluation, and use explicit local scratch budgets.
Do not equate alignment loss or a memory estimate with clinical
accuracy or measured speedup.

## Joint thin-detail and instance development
See docs/AI_JOINT_DETAIL.md for explicit ready candidate-derived ROIs
and exhaustive untruncated tear supervision. Do not interpret
unassigned instance voxels or proposal conflicts as reviewed anatomy.

## Paired cohort propagation audit
See docs/AI_PROPAGATION_COHORT.md for existing frozen test predictions
and native histories. Preserve every case and report missingness;
descriptive associations do not prove causal uncertainty or clinical
accuracy. Never publish a release from this audit alone.

## Measured runtime benchmarks
See docs/AI_RUNTIME_BENCHMARK.md. Separate strong and weak scaling,
warmup and timed phases, and synthetic runtime evidence from actual
medical training. Do not estimate GPU speedups or submit jobs without
explicit approved resources.

## ONNX and provider parity
See docs/AI_ONNX_PARITY.md. Require actual executed provider evidence
and numerical parity on pinned probes, not provider availability alone.
Do not claim TensorRT speedup, patient accuracy or full-volume equivalence
from a static export. Keep all probes and raw logits local.

## Matched native comparisons and research candidate
See docs/AI_RESEARCH_CANDIDATE.md. Require matched image-only prompts,
existing independently verified results, actual GPU evidence and
model-linked ONNX/FSI receipts. Missing data remains a blocker;
never publish a release or authorize medical use through this audit.

## HPC pipeline v2
See docs/AI_HPC_PIPELINE.md. Require a frozen shared workspace and
approved rank layout. Preserve complete epochs; do not claim GPU
speedup from CPU regression or silently migrate v1 checkpoints.

## FSDP2 checkpoint probe
See docs/AI_SHARD_REPLAY.md. Do not equate DCP CPU control with
CUDA FSDP2 qualification or migrate real training checkpoints.

## Unified local inference
See docs/AI_LOCAL_INFERENCE.md. Require pinned weights, explicit
operator settings and local evidence paths; do not equate a cached
engine or reference-free prediction with clinical qualification.

## Local task orchestration and freeze
See docs/AI_LOCAL_STUDY_JOBS.md. Never submit jobs, fabricate
reviewed inputs, repeat completed computations or publish a
research release autonomously. Keep local evidence and identities private.

## Distributed training and reviewed native workflow
See docs/AI_FSDP_DEVELOPMENT.md, AI_MULTINODE_EDITOR.md and
AI_ENSEMBLE_NATIVE_CHAIN.md. Preserve all completed evidence,
abstention masks and explicit reviews. Never confuse CPU contract
tests with FSDP2 CUDA or native medical qualification.
