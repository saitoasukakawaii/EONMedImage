# MEDIMG-IMAGING-05: longitudinal dissection morphometry

Research-only analysis of reviewed lumen masks on a reviewed LPS/mm centerline.
Reuses the section-profile sampling geometry and the CPR bounded subdivision
contract. It does not infer a normal reference, diagnose stenosis or select a
branch automatically.

## Local JSON request

```json
{
  "masks": {"true_lumen": "tl.nrrd", "false_lumen": "fl.nrrd"},
  "paths": "centerlines.json",
  "path_index": 0,
  "half_width_mm": 25,
  "sample_step_mm": 0.5,
  "station_step_mm": 1,
  "references": {
    "true_lumen": {
      "start_mm": 5,
      "end_mm": 15,
      "threshold_fraction": 0.5,
      "reviewed": true
    }
  },
  "reviewed": true
}
```

Run `eonmedimage longitudinal-profile local-spec.json new-profile.json` or
select Longitudinal dissection profile in the local workbench. Use paths relative
to the request. Optional flap and thrombus masks follow the section-profile
contract. Omit references for descriptive analysis only. The numeric values
above are examples, not clinical thresholds.

## Stations and eligibility

All original centerline vertices are retained; each segment is subdivided
with bounded physical spacing. Every output station has an original vertex
index or -1 for an inserted station. Lengths are measured from the supplied
path start. The original normal-section measurements and flags are retained.
A separate target series is available for true_lumen, false_lumen and
labelled_lumina (sum of the two labelled areas, not total vessel area).

A target is eligible only when its section is geometrically valid and its
required lumen label(s) each have positive area and a single 4-connected
component. A missing sampled label is not an occlusion diagnosis. Multiple
components, FOV clipping and ROI edge contact exclude that target from the
longitudinal summaries. Eligible individual stations are retained, but a
length or area integral uses only consecutive eligible station pairs.
No interpolation across invalid gaps, extrapolation, or missing-label
zero substitution is performed.

## Descriptive summaries and optional area-reduction candidates

For each target the report includes sampled minimum and maximum areas with
station IDs, contiguous eligible runs, covered arc length and fraction,
and the arc-weighted mean area on those intervals. A standalone eligible
station has zero length coverage. The equivalent circle diameter is an
area-derived metric, not a measured minor axis or actual lumen diameter.

A separately reviewed reference interval can be supplied for each target.
Its endpoints must be inside the supplied path, with full eligible coverage.
Reference area is the piecewise-linear area integral divided by interval
length; reference bounds may lie between stations. Reduction fractions
are 1-A/Aref and 1-sqrt(A/Aref); negative values indicate larger sampled
area than the explicit reference. Thresholds apply only to the area fraction.

Candidate intervals group adjacent above-threshold samples, linearly
interpolating threshold crossings within eligible pairs. Boundaries at
path endpoints or invalid gaps are censored, and the reported length is
only the observed support, not the complete lesion length. Peak reduction
is a sampled value. No smoothing, uncertainty estimate, hemodynamic
interpretation or clinical grading is supplied. Changing the reference or
sampling spacing can change these research metrics.

## Verification

Manufactured tests cover analytic rectangular area reductions, rotated and
reflected LPS geometry, fractional reference bounds, nonuniform station
spacing, missing labels, ROI clipping, multiple components, gap-censored
intervals, invalid references, CLI/workbench dispatch and non-overwrite.
Patient-specific accuracy, workflow usability and clinical interpretation
require independent qualification. Keep all medical data and reports local.
