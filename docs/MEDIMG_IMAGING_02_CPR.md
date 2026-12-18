# MEDIMG-IMAGING-02 — curved planar reformat (CPR)

Research-only centerline-guided intensity and label resampling. No solver,
mesh generation, segmentation inference or diagnostic interpretation.

For a projection across the local vessel frame, see
[thick-slab image review](MEDIMG_IMAGING_11_SLAB.md).

## Local workflow

Use an intensity volume supported by the existing volume reader, and a
reviewed LPS/mm path file from `eonmedimage paths`. Optionally supply a
nonnegative integer label volume on the same physical voxel grid.

```json
{
  "image": "cta.nrrd",
  "overlay": "reviewed-labels.nrrd",
  "paths": "paths.json",
  "path_index": 0,
  "half_width_mm": 15.0,
  "sample_step_mm": 0.25,
  "station_step_mm": 0.5,
  "angles_deg": [0, 45, 90, 135],
  "reviewed": true
}
```

```sh
eonmedimage cpr cpr-spec.json new-cpr.npz
eonmedimage gui
```

The local workbench provides **Curved planar reformat (CPR)** to generate
the archive and **CPR preview** to inspect it. The preview supports angle
selection, grayscale window bounds, optional exact positive label ID
highlighting and integer station/offset selection with source LPS point,
intensity, validity and label. No upload is needed. All source and derived
patient data remain in controlled local storage.

## Coordinates and interpolation

Every original centerline vertex is retained exactly; segment subdivision
limits the station spacing to the requested maximum. Actual arc length
and source vertex indices are recorded. Existing parallel-transport
frames define the local offsets. An angle selects a direction in the
normal plane; each sample corresponds to origin + offset * direction.
The centerline and frame arrays make the pixel-to-LPS mapping explicit.
They do not constitute a globally affine image. Stations can be
nonuniform, and the preview vertical axis is **station index**, not a
uniform physical distance. The pixel inspector provides physical length.

Intensity uses trilinear interpolation on the source voxel-center
support; out-of-support samples are NaN and have a separate false validity
mask. Labels use nearest voxel lookup without converting integer IDs
to floating point. Invalid label samples are zero placeholders, not
anatomical background. Inverse-affine roundoff at half-voxel ties is
snapped toward the higher voxel index, matching the MPR label sampler.

The NPZ contains intensity, valid, optional overlay, angle and offset
axes, arc length, LPS origins and frame vectors, original vertex
mapping, and schema metadata. It is not a DICOM or NIfTI volume and
must not be assigned a fabricated affine. Tight bends or nearby branches
may cause the strip to overlap or sample unrelated anatomy. The method
does not certify injectivity, geometric area preservation, clinical
accuracy, or a smooth anatomical surface. Frame directions can differ
from those of the unsubdivided section-profile path; shared original
vertices can be linked by the recorded vertex index.

Budgets: 4096 stations, 16 angle views, 512 offset samples on either
side and 4 million total pixels. The preview validates local archive
shape, coordinate and validity contracts before displaying data.
Do not load untrusted archives.

## Verification

Local targeted tests: 43 passed, including 30 new CPR, preview and
mocked panel tests plus 13 existing section-profile tests. Analytical
linear intensity fields on rotated/reflected anisotropic grids verify
the sample map; integer overlays retain uint64 IDs, and invalid
regions cannot masquerade as real zero intensity. Mocked panel tests
do not replace a real Streamlit runtime or browser test. Actual
medical IO and full repository CI are pending at the time of upload.
