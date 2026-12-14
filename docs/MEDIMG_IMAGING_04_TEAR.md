# MEDIMG-IMAGING-04: reviewed tear morphometry

This workflow measures explicitly reviewed tear segmentation masks. It is distinct
from `tear-candidates`, which enumerates unreviewed direct TL/FL contact patches.
Neither workflow diagnoses a tear from raw CTA.

## Local reviewed JSON specification

```json
{
  "coordinate_system": "LPS",
  "units": "mm",
  "reviewed": true,
  "true_lumen": "tl.nrrd",
  "false_lumen": "fl.nrrd",
  "tears": {"reviewed_tear_1": "tear1.nrrd"},
  "paths": "centerlines.json",
  "path_index": 0
}
```

Run `eonmedimage tear-morphometry local-spec.json new-report.json`, or select
Reviewed tear morphometry in the local workbench. Paths are relative to the
specification. All mask files must have identical physical geometry, be binary
and mutually exclusive. Each tear must be face-connected, contact both lumina
and be separate from any other named tear. Cropped volumes exceeding the
voxel budget are rejected. Omit both paths and path_index for no centerline
projection. The path document follows the existing LPS/mm centerline format.

## Measurements and interpretation

- Volume and centroid are reconstructed from the reviewed tear voxels.
- TL and FL interface areas count physical shared voxel faces, with normals
  oriented TL to tear and tear to FL. Reflected orientations are supported.
- The TL-contact to FL-contact centroid chord is a geometric direction, **not**
  a measured or inferred direction of blood flow. Opposing faces can cancel
  and coincident contact centroids leave the direction undefined.
- Signed projected face areas and absolute face projection sums are separate
  from surface area. They do not compute the union of projected faces, a
  minimum throat area or a smooth/effective orifice area.
- Centerline projection uses the closest piecewise-linear segment. Tied
  distinct stations and ambiguous tangents are explicitly flagged instead
  of silently selecting a branch or defining an angle at a kink.
- If a tear touches the cropped image boundary, complete measurements are
  null and the observed location is retained for review. Direct TL/FL contact
  elsewhere is flagged, not silently classified.

An optional contours object may contain a separately reviewed planar boundary
for a named tear:

```json
{"reviewed_tear_1": {
  "reviewed": true,
  "planarity_tolerance_mm": 0.1,
  "points_lps_mm": [[10,20,30],[10,22,30],[10,22,34],[10,20,34]]
}}
```

Use an ordered simple polygon without a repeated closing point. The explicitly
provided tolerance bounds the maximum vertex-to-best-fit-plane residual.
Nonplanar beyond that tolerance, degenerate, self-intersecting and backtracking
contours are rejected. The report gives projected polygon area, perimeter,
centroid, equivalent-circle diameter and a plane normal, oriented toward FL
only if the geometric chord determines its sign. The contour must lie within
the source voxel extent; its correspondence to the named tear is a separate
manual review, not verified by an automated segmentation rule. This projected
planar area is not the voxel-face contact area, a hydraulic area, or a clinical
measurement of the true nonplanar aperture. No contours are evaluated for a
truncated tear.

Tests cover analytic physical areas on anisotropic/reflected/rotated masks,
reviewed planar polygon area, invalid anatomy, clipping, ambiguous stations,
and CLI/workbench review and non-overwrite contracts. No real patient data,
diagnostic validation, flow solver or automatic entry/re-entry classification
is included. Keep medical inputs and reports in controlled local storage.
