# Original-grid paired diagnostics (AI-71–76)

This adds a read-only diagnostic report to the existing independently
checked cohort evidence. It does not replace the frozen Graz study gate,
the existing group-bootstrap Dice comparison or native solver checks.
Use only after both frozen predictions are present; do not tune on the
held-out cases. Example for the existing formal study:

    python -m eonmedimage.ai_pipeline.native_pair study/graz/dataset.json \
      study/nnUNetTrainer-test study/nnUNetTrainer-inference.json \
      study/nnUNetTrainerEONTopology-test study/nnUNetTrainerEONTopology-inference.json \
      /local/audit-01.json --max-skeleton-voxels 20000000

The budget is illustrative and limits only the padded union crop for
Lee skeletonization, not the full evidence-checker's host RAM needs.
Use a suitable local allocation; run on a quiescent workspace. The
frozen dataset, model configs, cohort policies and original prediction
and ground-truth fingerprints are checked. Corrected packs are rejected.
This generic comparison does not independently certify the study's
prespecified training process: use the existing formal verify-only
study audit for that purpose.

All labels use the supplied model vocabulary. In the Graz TL/FL
protocol labels 1 and 2 correspond to true and false lumen. Confusion
matrices use reference rows, prediction columns including background.
Dice and surface distances are independently rechecked using the
existing original-grid definition (surface voxel-center distances,
HD95 = max of directed 95th percentiles, pooled ASSD; not area-weighted).
Absent classes leave undefined surface metrics as null. Report signed
and absolute physical volume errors, component counts, Lee skeleton
overlap/clDice and physical disagreement extents. Skeletonization is
voxel-grid based, not a reviewed anatomical centerline, particularly
for anisotropic grids. Empty skeletons or excessive crop budgets are
explicit unavailable statuses. Two-model disagreement is not calibrated
uncertainty. Do not interpret it as probability of a segmentation error.

All cases remain visible. Patient groups receive equal weight in paired
means, but a metric is not summarized as a complete-cohort comparison
if any case is missing or undefined. The original Dice gate and reference
coverage are separate from diagnostic availability. The archive is
created exclusively even for negative scientific results. Save the
printed archive SHA separately; rerun the same command with
--verify-sha256 SHA to recompute without replacing it. Exit 2 indicates
the original cohort gates did not pass, not an instruction to rerun
inference or to adjust thresholds.

## AI-77–80 boundary

Native physical volume errors are segmentation diagnostics, not surface
reconstruction or mesh/CFD errors. Existing geometry_sensitivity,
mesh_uncertainty, solver_qualification and fsi_sensitivity provide
separate reviewed workflows. Do not use unreviewed held-out predictions
as accepted anatomy or claim patient-specific solver validation. The
actual paired reviewed geometries, comparable mesh discretizations,
native solver receipts and independently checked histories are still
required. No real GPU or 40-case accuracy result is produced by this
change. Keep all data and diagnostics on the local server.
