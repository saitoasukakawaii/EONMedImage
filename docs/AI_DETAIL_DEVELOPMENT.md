# AI-115: frozen candidate-derived high-resolution development data

Two separate stages prevent reference-driven ROI expansion:

    python -m eonmedimage.ai_pipeline.detail_development freeze spec.json plan.json
    python -m eonmedimage.ai_pipeline.detail_development prepare plan.json PLAN_SHA fine
    python -m eonmedimage.ai_pipeline.detail_development check fine RECEIPT_SHA

Spec schema eonmedimage.ai.detail-development.v1 requires absolute
dataset and declaration paths (development-only original manifest
and partial declaration), candidates (exact case map of evidence,
evidence_sha256 and source="image_only_prediction"), candidate_ids
(label IDs used for the ROI), target_ids (flap 3 and/or tear 4),
roi (margin_mm, max_voxels, max_instances, max_roi_voxels,
max_total_roi_voxels), spacing_mm (null/native or positive finer xyz
spacing), min_observed_coverage and max_total_output_voxels.

The freeze stage verifies actual reference-free original prediction
packs and reconstructs physical candidate boxes without opening source
reference volumes. The source declaration is hashed only. The operator
is responsible for genuine image-only candidate generation and
development split integrity, including any locator's training data.

Preparation verifies the frozen plan, then checks observed target
coverage using the union of boxes. Missing candidates, insufficient
coverage, resampling label loss or exceeding a budget block the
entire derived dataset. It never repairs the ROI using the reference
or silently deletes a difficult case. Image interpolation cannot
recover anatomy below the acquired resolution.

Each retained crop inherits the parent patient group and split.
Exhaustive present/absent states are localized to the ROI; unknown
and partial remain nonexhaustive. Explicitly supervised all-zero
crops are retained as negatives. An all-zero crop without any
exhaustive negative class blocks preparation. v2 training uses the
new partial_data loader and uniform sampling for such negative
crops; the legacy dataset/Case.load and v1 trainer remain unchanged.
Use the ready derived dataset.json and declaration.json as inputs to
partial_resume. Check validates frozen output assets and coverage,
not a new model run or independent reference truth.

This change extends v2 code identity (earlier v2 checkpoints, if any,
must use their pinned version). It does not migrate previous receipts.
CI includes actual synthetic fine-crop training and missed-candidate
rejection. Actual high-resolution clinical specialist accuracy
remains unverified; no patient data is uploaded.
