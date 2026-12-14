# MEDIMG-IMAGING-07: paired-phase CTA alignment and remodeling

Research-only paired baseline/follow-up analysis. Uses reviewed native labels
and a proper rigid transform. Repeat paired comparisons for additional time
points using the same baseline. No automatic longitudinal branch matching,
clinical diagnosis, tissue displacement, or deformable remodeling inference.

## Specification

Supply a local reviewed JSON request (paths relative to the request):

```json
{
  "fixed_image": "baseline.nrrd",
  "moving_image": "followup.nrrd",
  "fixed_labels": "baseline-labels.nrrd",
  "moving_labels": "followup-labels.nrrd",
  "label_ids": {"true_lumen": 1, "false_lumen": 2},
  "paths": "baseline-paths.json",
  "path_index": 0,
  "section": {"half_width_mm": 20, "sample_step_mm": 0.5, "station_step_mm": 1},
  "coordinate_system": "LPS",
  "units": "mm",
  "reviewed": true,
  "registration": {
    "mode": "supplied_rigid",
    "fixed_to_moving_lps": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
    "validation_landmarks": [
      {"id":"v1","fixed_lps_mm":[10,10,10],"moving_lps_mm":[10,10,10]},
      {"id":"v2","fixed_lps_mm":[20,10,15],"moving_lps_mm":[20,10,15]},
      {"id":"v3","fixed_lps_mm":[10,20,20],"moving_lps_mm":[10,20,20]}
    ],
    "max_validation_error_mm": 1,
    "min_common_support_fraction": 0.8,
    "reviewed": true
  }
}
```

Example coordinates, transform and thresholds are illustrative, not clinical
defaults. Each phase must have an aligned scalar intensity and integer label
volume; zero is background, optional flap/thrombus IDs are explicit and no
unknown IDs are silently remapped. Both phases require a nonempty reviewed
true lumen, matching the normal-section measurement contract. A wholly
absent TL is rejected rather than interpreted as occlusion.
Crop to at most 8 million voxels per source
volume. Import DICOM locally via the existing reviewed volume workflow.

Run `eonmedimage phase-remodeling local-spec.json new-report.json`, or select
Paired-phase CTA remodeling in the workbench. Existing outputs are rejected.
The output preserves source voxel/geometry SHA-256 fingerprints.

## Registration and acceptance

Transform convention: fixed/baseline LPS point -> moving/follow-up LPS point.
Three modes: supplied_rigid (explicit 4x4 matrix), landmarks (replace matrix
with fit_landmarks, proper rigid least-squares Kabsch fit), intensity_rigid
(replace matrix with iterations, uses existing optional SimpleITK registration).
The supplied/estimated transform must be proper rigid (no reflections, scale
or shear). Validation landmarks are required for every mode. Each fit and
validation set contains at least three distinct, noncollinear, in-FOV named
point pairs. Landmark mode rejects reuse of fitting IDs or coordinates for
validation. Validation points must actually be independently reviewed; no
software can certify that a user supplied independent anatomical landmarks.

Reports include held-out individual residuals, RMS and maximum TRE, fit residuals
when applicable, and the forward/inverse matrices. A maximum-error gate and
bidirectional common voxel-center support gate must both pass. Rejects retain
a diagnostic JSON report, null remodeling, and nonzero CLI exit status.
Thresholds are user-supplied research gates, not validated clinical acceptance.

Common support uses bounded chunks of native source voxel centers mapped to
the opposite phase, nearest exact integer label sampling, and explicit
validity. It reports both directions separately, including label-specific
support and descriptive Dice on jointly sampled support. Dice is not an
acceptance gate because anatomy may genuinely change. These are directional
sample counts, not a symmetric physical overlap volume.

## Remodeling

Native label volume is the observed voxel count times native voxel volume;
do not interpret it as a complete vessel volume. Complete-volume change is
withheld when either label is absent, touches an image boundary, or has
native voxel centers outside the opposite phase's mapped support.
Cropped ROIs and annotations require separate anatomical review even if the
boundary check passes. No relative change is supplied for a zero baseline.

For section comparison, re-express moving geometry in baseline LPS using the
inverse rigid transform, preserving native voxel arrays. Both phases use
the same baseline centerline subdivision and transported normal-section
frames, without interpolating a label volume to a common grid first.
Report paired area/equivalent-circle-diameter differences, relative changes,
and matched station positions in both phases. Withhold a difference when
either section is clipped, absent or has multiple target components.
Report paired arc coverage without bridging gaps; no biological
correspondence is guaranteed by geometric registration alone.

Tests include manufactured translations and rotations with reflected,
anisotropic native grids, exact integer labels, independent TRE rejection,
support rejection, invalid transforms, missing/truncated label checks,
backend transform-convention mocking, CLI and non-overwrite contracts.
The existing SimpleITK identity test remains in the full medical CI.
No real patient qualification; keep all data and output in controlled local
storage.
