# AI-99–100: frozen model ensemble and independent calibration study

This local research runner connects the new compatible DissectionNet
development checkpoints to actual native full-grid inference. For
larger volumes it uses the existing MONAI sliding-window implementation.
It retains raw original-grid per-model evidence and independently
rechecks that evidence without rerunning inference.

    python -m eonmedimage.ai_pipeline.dissection_ensemble spec.json study
    python -m eonmedimage.ai_pipeline.dissection_ensemble spec.json study --verify-sha256 SHA

spec.json schema eonmedimage.ai.dissection-ensemble.v1 fields:
evaluation_manifest, declarations, models, device (canonical cpu or
cuda:N), inference, bins, min_bin_voxels, min_dice, min_groups,
min_positive_groups, max_total_roi_voxels.
Each of 2–8 model entries contains name, run (previous partial-training
directory), receipt_sha256 and development_manifest. Distinct
checkpoint identities are required but do not establish model independence.
The original code and assets must match the training receipts.
inference: roi_size (xyz), overlap, max_host_bytes, max_case_voxels.
All six class positive-group coverage thresholds must be explicitly
positive in calibration and test, as well as the total group threshold.

The evaluation manifest must contain ONLY validation (a new calibration
cohort, not the training validation data) and test groups. Verify
development/evaluation group separation and numeric duplicate images.
declarations schema eonmedimage.ai.ensemble-reference.v1, class_ids
(1 TL, 2 FL, 3 flap, 4 tear, 5 wall, 6 thrombus), cases (all case IDs).
Each declaration contains reviewed=true, image_sha256, reference_sha256,
states (all classes present or explicitly absent), roi (local mask
path), roi_sha256. ROI selection is an operator-supplied prespecified
policy, not inferred from test labels. The code checks declarations,
not their medical truth. Unknown and partial labels block this
exclusive six-class evaluation. The existing Graz TL/FL-only
reference set cannot satisfy it.

Calibration is fitted to empirical top-vote correctness on the
separate calibration ROI and archived before reading held-out
references. Ties abstain and bins without coverage abstain. This is
not a calibrated class probability or medical confidence. The existing
calibration implementation is voxel weighted, not patient weighted.
Per-model Dice and structural gate failures remain visible; the
result is archived even if scientific gates fail. Verify-only rebuilds
the calibration and scores from stored evidence without inference.
Use new output for a new attempt; interrupted runs remain for
inspection, no implicit resume. All inputs and reports stay local.

CI uses explicit synthetic checkpoint fixtures and real CPU model
forward; previous partial-training CI separately runs actual synthetic
optimization. No real six-class annotated held-out study, published
foundation weight inference, or clinical validation has been completed.
