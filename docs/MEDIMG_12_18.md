# MEDIMG-12–18 development and validation gates

Research-only development baseline, not clinical software. MEDIMG-01–11 are preserved from v0.1.0; see their historical report. The v0.2.0 code adds the following **bounded** implementations. A successful synthetic test is not clinical or downstream qualification.

| ID | Implemented | Remaining acceptance gate |
|---|---|---|
| 12 | Slicer scripted module, NRRD round-trip, explicit threshold CLI | Real Slicer runtime, rotated LPS/RAS round-trip, cancellation and large-volume interaction |
| 13 | Explicit exclusive TL/FL/flap/tear labels, face-connectivity, contact areas, visualization surfaces; dual-tear phantom | Real annotated CTA, automatic tear identification, robust complex branch fusion and patient topology |
| 14 | Assumed/image-derived thickness provenance, sensitivity factors, nearest exterior voxel-centre estimate | Normal thickness and resolution uncertainty, conforming flap/wall meshes, patient FSI |
| 15 | Explicit VENC/radian calibration, user-specified alias correction, background phase estimate, signed PC-MRI integration and SI waveform | Vendor DICOM encoding, automated unwrapping, independent real PC-MRI validation |
| 16 | Fixed-to-moving affine sampling, optional SimpleITK rigid/B-spline, displacement samples; calibrated 4D flow NPZ and oriented planes | Real MRI registration, deformation Jacobian, vendor 4D flow ingestion and measured wall-motion validation |
| 17 | Local MONAI sliding-window and nnU-Net v2 predictor adapters | Actual model weights, trained model acceptance, license and dataset validation |
| 18 | Synthetic end-to-end segmentation and bundle tests, Dice/IoU/HD95/ASSD, explicit downstream CI | Repeat EONMesh qualification for later changes, EONSim FSI with reviewed boundary conditions, public reference CTA with allowed license |

## Equations and conventions

* Scalar arrays are `xyz` and physical coordinates LPS/mm. Flow arrays are `txyzv`, LPS vector components m/s, time in seconds. Fixed-to-moving transform maps fixed physical points to moving physical points; inverse transform has different meaning.
* Phase calibration: `u=(phi+2*pi*k-background)*VENC/pi`; integer alias corrections are explicit, not automatically guessed. PC-MRI flux is `sum(u_normal*mask)*du*dv*1e-6` in m³/s. Positive normal is explicitly chosen by the user. Plane sampling uses trilinear interpolation on the physical grid; mask values are pixel-center quadrature. No conservative mesh projection is asserted. Cycle integration closes a periodic trapezoid with the first sample at the supplied period; endpoint duplication rejected.
* Dissection uses mutually exclusive voxel labels and face-connected fluid. A tear is an explicit fluid label in contact with both lumina, not a wall marker. Contact area is the sum of voxel face areas and is not smooth orifice area. Visualization surfaces are reconstructed separately; not a conforming FSI interface. Unlabelled TL-FL communication fails closed.
* Wall estimate uses nearest exterior voxel centre from lumen boundary; this is not a normal wall thickness measurement. Assumed and estimated values have distinct provenance. Truncated outer envelopes are rejected.
* HD95 is max of directed 95th percentiles of boundary voxel-centre distance; ASSD pools both directed sets. These are voxel-based reference metrics, not exact triangle-surface distances.

## Independent analytic checks

`tests/test_advanced.py` contains expected tear contact areas (7×5 and 5×5 faces at 0.25 mm²), closed dissection topology, thickness of a nested synthetic cube, signed plane integration at known constant velocities, rotated physical coordinate grid and affine translation. The synthetic CTA threshold returns the reference mask, and exports a two-port EONMesh bundle. This does not establish actual volume mesh quality or clinical segmentation performance. Optional dependencies, real Slicer, VMTK and trained AI models require separate tests; skipped tests are not accepted.

## Privacy and reproducibility

Do not commit any patient data, raw headers, real geometry, logs or checkpoints to this public repo. Deleting DICOM fields alone is not anonymization. Model weights must be trusted local inputs, reviewed for license and security. Use headless batch processing where possible. Clinical use is outside scope.

## Headless advanced CLI

`dissection` takes a JSON object with relative `true_lumen`, `false_lumen`, `flap` binary image paths, optional `wall` and `thrombus`, and `tears` as a list of `{name,path}`. All labels must align and be exclusive. `dissection-phantom` generates the analytic labels. Output has a distinct checksum manifest; no solver-ready configuration is emitted.

`flow-import` takes `frames` (one list of three relative scalar volume paths per phase), `times_s`, explicit `basis` (LPS/RAS/image_axes) and `velocity_units` (m/s, cm/s or mm/s). It converts only calibrated components. `flow-plane` takes the resulting NPZ and JSON with `origin_mm`, orthonormal `u`, `v`, `normal`, regular `u_mm`, `v_mm` sample axes, and `mask_npy` relative path to a boolean 2D mask. Output CSV has columns `time_s,flow_m3_s`. No mesh boundary application is implied; verify signs and time convention before solver use.

## CI evidence and cross-platform correction

The initial v0.2.0 commit `ef5e809032964cd7c04d94006b991430794ebe9e` was tested by GitHub Actions run [49095719807](https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49095719807). Linux core (Python 3.10/3.12), medical/geometry (27 passed, 2 skipped), MONAI synthetic adapter (1 passed), and pinned EONMesh integration (1 passed) succeeded. Both Windows core jobs failed on the same bundle manifest path separator defect. Manifest keys now use POSIX relative paths on every platform; tests explicitly check portable paths in both bundle schemas. Later commit results must be assessed separately. This evidence establishes synthetic EONMesh volume generation at the pinned revision, not EONSim FSI or patient-specific validation.
