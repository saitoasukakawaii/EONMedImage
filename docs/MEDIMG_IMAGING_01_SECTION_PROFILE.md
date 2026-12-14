# MEDIMG-IMAGING-01 — Centerline-normal dissection morphometry

Research-only image-space measurement of reviewed binary labels. This
module does not construct meshes, solve flow, estimate pressure, diagnose
dissection or classify thrombus from intensity.

Use the existing `eonmedimage paths` JSON (LPS, mm) and choose one
path explicitly. The specification is local:

```json
{
  "masks": {
    "true_lumen": "tl.nrrd",
    "false_lumen": "fl.nrrd",
    "thrombus": "thrombus.nrrd",
    "flap": "flap.nrrd"
  },
  "paths": "paths.json",
  "path_index": 0,
  "half_width_mm": 15.0,
  "sample_step_mm": 0.25,
  "reviewed": true
}
```

```sh
eonmedimage section-profile local-spec.json new-profile.json
```

The same workflow is selectable in the local Streamlit workbench. The
command only prints station counts and writes a new file; it will not
overwrite an existing report. Keep masks, centerlines and the report
in controlled local storage. Do not upload patient anatomy to GitHub.

The two lumen masks are required, flap and thrombus are optional.
All supplied masks must be binary, disjoint, and have the same
image shape and LPS affine (using the existing Spatial.same contract).
An explicitly supplied empty false lumen is distinct from a missing
optional label. It does not establish complete false-lumen thrombosis.

At each path vertex, use the existing parallel-transport frame and
sample the piecewise constant nearest-voxel label on a square physical
grid. Integrate area as sample count times pixel area; equivalent
diameter is 2 sqrt(A/pi). Record 4-connected component counts,
centroids in LPS mm, and TL area divided by TL + FL area.
TL + FL excludes any separate tear or thrombus labels; this is not
a measured total aortic cross-section. Multiple components are reported,
never silently reduced to one. The explicit path and label semantics
require user review, especially near branches, tears and sharply bent
centerlines.

A sampled label touching the ROI edge or a plane extending beyond
the image voxel support yields null measurements and a status, not
partial area. This is a sampled edge check, not a guarantee that all
anatomy is in view; disconnected structures outside the ROI or missed
by the grid remain possible. Missing labels are null, sampled absence
has zero area and no centroid. Pixel size, orientation, voxel
quantization and segmentation quality affect the measurements;
oversampling does not recover subvoxel anatomy. No clinical accuracy
or general patient validation is claimed.

The profile is bounded to 2048 stations, 256 half-width samples and
20 million total sample points. The actual sample half-extent is
reported alongside the requested half-width.

Local targeted regression: 13 passed using synthetic masks. The uploaded
measurement and test blob hashes match the locally exercised files:
`0ead33ff5c019c8606a26e3b913326141bd19cce` and
`43eea43ab4e09cd1a1a436e1a3dd68bf9eed4715`.
Full repository integration and actual medical formats require CI.
