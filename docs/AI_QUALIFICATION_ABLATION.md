# AI-101–104: native weight qualification and matched development ablations

These tools run on an operator-controlled local server. They do not
download or claim access to published pretrained assets, schedule GPU
jobs, or select patient prompts. The full Graz 40-case protocol remains
unchanged (see AI_FULL_STUDY_EXECUTION.md and AI_GRAZ_SLURM_AUDIT.md).
No new real GPU result is asserted by these commands.

## Native foundation checkpoint and reference study

    python -m eonmedimage.ai_pipeline.foundation_study preflight spec.json
    python -m eonmedimage.ai_pipeline.foundation_study study spec.json local-run
    python -m eonmedimage.ai_pipeline.foundation_study study spec.json local-run --verify-sha256 SHA

spec.json schema eonmedimage.ai.foundation-study.v1 contains dataset
(test-only existing dataset manifest), target_reference_id (positive
reference label), device (canonical cpu or cuda:N), min_dice,
min_positive_groups, timeout_s, and cases (exact case IDs). Each case
contains plan (existing native foundation prompt JSON), plan_sha256,
image_sha256 and prompt_source="operator_image_only". The operator
must establish independent prompting, class semantics and source
data suitability; this is a declaration, not a guarantee of blindness.
Preflight reads actual safe tensor state, checks source or MONAI
version and hashes, but does not establish model architecture/accuracy.

One fresh isolated interpreter per case calls the existing native
foundation adapter. Only then is the reference loaded for independent
target-specific scoring. Failed inference without a pack is recorded;
partial output is preserved for inspection. A completed study is
verified from raw evidence with its externally saved result SHA,
without model inference. --reuse is allowed only for an incomplete
matching workspace; a failed case is not implicitly retried. All
predictions, references, prompts and receipts stay local. Full image
Dice includes errors outside the supplied ROI. A user-supplied prompt
is part of the intervention, not independent evaluation truth.

## Matched loss / transfer ablations

    python -m eonmedimage.ai_pipeline.partial_ablation plan ablation.json local-ablation
    python -m eonmedimage.ai_pipeline.partial_ablation run local-ablation PLAN_SHA baseline
    python -m eonmedimage.ai_pipeline.partial_ablation run local-ablation PLAN_SHA dice
    python -m eonmedimage.ai_pipeline.partial_ablation status local-ablation PLAN_SHA

ablation.json schema eonmedimage.ai.partial-ablation.v1 contains
contrast ("loss" or "transfer"), dataset (development only),
declaration, device, policies (map of named existing partial-training
policy files; requires baseline). All common training settings,
seeds, patch selection, architecture and budgets must match. Loss
contrast baseline is marginal CE only (dice_weight=thin_weight=0);
other arms vary only these two weights. It does not deliberately
mislabel unknown structures as background. Transfer contrast baseline
is full fine-tuning with the same explicit compatible pretrained
encoder as LoRA and optional frozen arms. No arbitrary foundation
checkpoint conversion is performed.

Run arms separately on approved resources. A completed arm is
verified/reused rather than retrained. Locks are never stolen; interrupted
old trainer computations are not epoch-resumable. Status checks
asset receipts and matched optimizer update counts, not independent
scientific superiority. Validation objective values from distinct
loss functions are not directly comparable. Use a prespecified common
held-out evaluation after all arms are frozen. No test data access
during development optimization.

CI exercises synthetic case failure/replay and actual small CPU
development loss ablations. Real pretrained weight forward, full Graz
GPU training, LoRA benefit and six-class clinical accuracy remain
unverified. No patient data is uploaded.
