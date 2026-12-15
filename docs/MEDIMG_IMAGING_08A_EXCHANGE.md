# MEDIMG-IMAGING-08A: verified scalar volume exchange

Research-only export of native intensity, mask and integer label volumes
to NPZ, NIfTI (.nii.gz), NRRD, MHA or VTK ImageData (.vti). This is not
DICOM SEG, DICOM SR, a surface mesh, or a clinical archive. A DICOM SEG
workflow must separately bind source SOP instances, frame of reference,
segment descriptions and binary frames.

## Local specification

```json
{
  "source": "reviewed-labels.nrrd",
  "kind": "label",
  "formats": ["nifti", "nrrd", "mha", "vti", "npz"],
  "max_geometry_error_mm": 0.001,
  "reviewed": true
}
```

Use `eonmedimage volume-exchange spec.json new-directory` or select
Verified volume exchange in the workbench. Input paths are relative to
the specification. The destination must not already exist; its parent
must exist. Select explicit formats and a physical tolerance in (0,0.1]
mm. The example tolerance is a research setting, not a clinical accuracy
claim. Install the existing medical extra for NIfTI/NRRD/MHA, geometry
extra for VTI. Input volumes are limited to 8 million voxels; crop
deliberately before this workflow if necessary.

## Format and geometry contract

The core uses native array indexing x,y,z and LPS millimetres. NIfTI
is serialized by the existing SimpleITK backend, which handles its
physical conventions. VTI stores point scalars (voxel centers), x-fastest
ordering, native origin/spacing/direction, and LPS/mm/semantic-kind
field metadata. Not all external VTK viewers honor direction matrices or
LPS metadata, so independently check the destination application.
No RAS conversion is applied to VTI.

Each output is reopened, compared to the original array with exact
voxel values and unchanged scalar kind/width, and checked at physical
corners and unit basis probes. Native handedness must agree. Boolean
volumes may be represented as uint8 (0/1) in non-NPZ formats; all integer
labels must remain exact. Unsupported dtype/backend combinations fail
rather than silently casting. No interpolation or resampling is used.

Outputs are staged before publication, then copied to an exclusive new
directory with a manifest written last. The manifest records source
voxel/geometry fingerprint, output SHA-256 hashes and per-format
round-trip receipts. A missing manifest is an incomplete publication.
Original files are untouched. No arbitrary DICOM headers are copied;
this is not anonymization, since voxels or anatomy can identify patients.

Verify later using `eonmedimage volume-exchange-verify original.nrrd new-directory`
or select Verify volume exchange bundle. The verifier requires the original
volume, checks the exact file inventory, hashes, source identity and
reopens all outputs. The manifest is reproducible evidence, not a signed
audit record. A different IO backend can change serialized metadata and
cause strict receipt verification to reject; this does not establish
interoperability with every external reader.

Synthetic tests cover reflected anisotropic geometry, exact uint64
labels on NPZ/VTI, boolean storage, optional medical-format round trips,
tampering, invalid geometry and CLI/workbench contracts. Actual clinical
DICOM SEG and external viewer qualification remain separate.
Keep all source images and outputs in controlled local storage.
