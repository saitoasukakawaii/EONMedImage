# MEDIMG-01–11 initial delivery status

This is a research baseline, not full release acceptance. Each row identifies implemented code and known validation boundary.

| Stage | Implementation | Evidence / open gate |
|---|---|---|
| 01 | Python packaging, headless CLI, synthetic examples, CI matrix | local CLI and tests; remote CI not run |
| 02 | Spatial, ImageVolume, physical coordinates | analytic affine/reflection, round-trip, invalid grid tests |
| 03 | classic DICOM, SimpleITK NIfTI/NRRD/MHA, metadata-minimal output | NPZ local round-trip; medical IO tests pending dependencies; no DICOM PS3.15 anonymizer |
| 04 | affine resampling, physical Gaussian, crop, isotropic Frangi | analytic linear-field and mask tests, constant Gaussian, finite Frangi |
| 05 | threshold, connected region-growing, morphological GAC | exact connected-component phantom, sphere Dice improvement |
| 06 | independent multi-label masks, overlap guard, derived surface | overlap rejection, disjoint label conversion |
| 07 | physical marching cubes, OBJ/VTP, VTK plane clipping | sphere volume, reflected coordinate test, tube area and planar ports |
| 08 | radius-weighted image path extraction, VMTK adapter | synthetic anisotropic tube and disconnected-seed tests; actual VMTK run pending |
| 09 | parallel transport, orthogonal reslice, contour extraction, polygon loft | straight tube area, curved-frame and invalid contour tests; no branch fusion |
| 10 | explicit vessel tree, topology, outlet tags and radius-derived morphology | parent and duplicate-label checks; explicit Y tree test |
| 11 | atomic SHA256 bundle, EONMesh v1 recipe, explicit port mapping | CLI end-to-end phantom, tamper rejection; actual EONMesh meshing pending |

Run `python -m pytest -q -rs`. Tests with unavailable dependencies are reported as skipped, not passed. See `docs/local_validation.txt` for the captured local environment and test output. A full release must run medical IO, VMTK and actual EONMesh validation in their compatible environments and independently inspect the resulting geometry. No patient-derived clinical claims are made.
