# MEDIMG-IMAGING-03: physical MPR

Research visualization of reviewed scalar volumes and optional aligned label/mask
volumes. Three linked orthogonal planes share one physical center and square
in-plane spacing; rotate the whole basis or export a single arbitrary plane.
No solver dependency, diagnostic interpretation, patient data, or clinical
qualification.

For MIP, MinIP, mean intensity, depth profiles and linked navigation to a
selected extremum, see [thick-slab image review](MEDIMG_IMAGING_11_SLAB.md).

## Headless use

Create a JSON specification with paths relative to that specification:

```json
{
  "image": "local-cta.nrrd",
  "overlay": "reviewed-labels.nrrd",
  "coordinate_system": "LPS",
  "units": "mm",
  "center_lps_mm": [12.5, -23.0, 45.0],
  "half_width_mm": 40.0,
  "pixel_step_mm": 0.5,
  "mode": "orthogonal",
  "basis_lps": [[1,0,0],[0,1,0],[0,0,1]],
  "reviewed": true
}
```

Run `eonmedimage mpr mpr-spec.json new-mpr.npz`. An existing output
is rejected. Omit overlay when not needed. Input formats follow the existing
volume reader (NPZ, NIfTI, NRRD, MHA); import DICOM separately using
the reviewed DICOM workflow. Source arrays are not modified.

Basis columns are right-handed orthonormal LPS unit vectors x, y, z.
Orthogonal plane (right, down, normal) axes are (x,y,z),
(x,-z,y), (y,-z,-x), respectively; the view names describe the unrotated
basis. Set mode to plane for just (x,y,z) using any valid basis.
The actual half-width rounds up to a whole pixel step, with at least one
pixel each side and at most 512 on each side. The grid center is exactly
the requested LPS point up to floating-point roundoff.

Archive arrays: intensity/valid/optional overlay are indexed
[view,row,column]. Invalid intensities are NaN, labels zero, validity false.
Trilinear intensities and nearest-voxel integer labels (including uint64)
are evaluated only inside the closed voxel-center box. Do not interpret
invalid samples as anatomy or label zero as proof of absence. The 4x4
pixel_to_lps matrices transform (column,row,normal_offset_mm,1); the
normal coordinate is in mm, not a slice index. Source geometry and view
names accompany the data. This is not a volume export or a DICOM series.

## Local workbench

Select Multiplanar reformat (MPR) to run the specification, or Linked MPR
viewer for a live local view. The latter takes a shared LPS center (blank =
physical image center), yaw/pitch/roll in degrees (active Rz Ry Rx in LPS),
half width and pixel step. All three views update from those same controls.
Inspect any row/column for the corresponding LPS point, validity, intensity
and exact integer label as text. Right/down vectors are displayed; no fixed
anatomical orientation labels are asserted for oblique views. Yellow lines
mark the center, magenta indicates invalid support, cyan highlights a
selected exact label. No mouse-driven crosshair navigation, segmentation
editing or arbitrary archive reloading is claimed.

## Validation

Manufactured tests cover world-linear trilinear sampling on anisotropic,
rotated/reflected sources, exact uint64 overlays, boundary validity,
singleton axes, shared-center geometry, input rejection, non-overwrite,
CLI dispatch and a mocked three-view panel. Repository-wide CI includes
the tests. Actual Streamlit browser and patient-volume validation remain
separate gates. Keep medical inputs and outputs in controlled local storage.
