# Full-field ROI localization (AI-64 alternative, research only)

The first actual four-case Graz CE/topology pilot had near-zero Dice. The
subsequent patch cascade (PR #14) has not yet reported a new result at this
checkpoint. Keep it independent; do not replace a queued or running
experiment with a changed model.

This alternative directly estimates a normalized half-open six-coordinate
3D box from the complete CTA. It does not produce TL or FL segmentation.
A small encoder retains global spatial information. Fixed intensity clipping,
anti-aliasing and fixed-size full field input use no reference-derived crop.
Pure LPS axis permutations/reflections are canonicalized via the acquisition
direction matrix; oblique acquisitions explicitly require preprocessing.
The box loss combines Smooth L1 with a penalty for predicted bounds that
exclude the labeled target. A training-only coordinate-wise median box is
the explicit comparison. The network is initialized around this prior.
Both strategies select only their own prespecified physical margins on
validation cases, then remain frozen for pilot scoring. No case-level
reference-guided fallback, no claim of anatomy or segmentation quality.

Public experiment: training 5–8, validation 9–10, pilot test 29 and 32.
These eight public cases are not the full-study final holdout 33–40.
Policy: 32x32x48 grid, eight initial channels, 25 fixed epochs, learning
rate 0.001, CT window [-200,600] HU, margins 10/20/30/40 mm, per-class
coverage >= 0.95 and ROI fraction <= 0.65. These are engineering gates.
The initial policy was chosen before this experiment, not validated by
results. Original full-volume references score both methods separately;
a failed validation strategy is retained as blocked, not silently repaired.
The split is small and nonrandom; it cannot establish superiority or
generalization. Failed coverage is a negative scientific outcome even if
the workflow completes. No actual GPU/full-resolution segmentation or
patient-specific CFD/FSI is implied.

Local commands:

    python scripts/ai_global_localizer.py train dataset.json policy.json run
    python scripts/ai_global_localizer.py evaluate dataset.json run
    python scripts/ai_global_localizer.py predict image.nrrd run box.json

Use --reuse to recheck the existing completed training result. This small
pilot does not implement epoch checkpoint recovery; interrupted training
requires explicit local investigation. The output is a physical ROI
proposal in source voxel indices and normalized LPS axis box, requiring
anatomical review before downstream use. It is not a vessel mask.
A separately trained fine model and independent scoring would still be
required before using the predicted crop in the full cascade.
No medical arrays or trained weights are uploaded by the dedicated CI;
only numeric development/pilot receipts. Do not publish private inputs.
