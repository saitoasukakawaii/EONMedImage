# MEDIMG-35–44: reviewed medical-to-multiscale research workflow

Base EONMedImage 6a8fb018d4f41be32338c4d8ec4a162f2c16bac7. EONMesh 2201f1c65d2c4fa19c650379f4b5cf127dc2d505, EONSim-new 833b28a9d1e9d645daf48e1ca0cb4c7125bed979, EONCardio0D d35b9be86e031e3f8d182a2b779bff9038fe73e0 are pinned for new native verification. EONCardio1D main 62882c6068e0a52c2960ab57749a72d0f401fa2e contains only its initialization README; no native import is claimed. No downstream source modification.

| ID | Research implementation | Remaining qualification |
|---|---|---|
| 35 | All 40 public CTA reference cases attempted, 37 historical passed, cases 12/20/23 targeted after unused-vertex compaction | Actual targeted receipts; reference reconstruction not predictive segmentation |
| 36 | Seeded TL/FL/thrombus competition within reviewed envelope, explicit local AI label remapping | Actual trained model/independent labels, no diagnostic HU threshold or fully automatic raw CTA |
| 37 | Edge-connected TL/FL contact-face patches, area, LPS centroid/normal, ordered centerline coordinate | Candidate contact is not proven intimal tear; need independent tear annotations, unresolved thin flap and gaps |
| 38 | Image-constrained normal ray through reviewed outer envelope with invalid-ray gate | Spatial-resolution and cap uncertainty; not histological thickness |
| 39 | DICOM linear RWVM, classic/enhanced frame selection, reviewed legacy stored-value calibration, independent LPS directions | Real vendor raw/private-tag validation and phase correction needed |
| 40 | P1 patch velocity interpolation, exact signed flux constraint with fixed rim and correction bound, EONSim native scalar waveform export | Arbitrary nodal velocity ingestion by native solver not qualified |
| 41 | Exact common-prefix path splitting and versioned SI tree | No 1D native executable in main |
| 42 | Explicit R/L/C/thin-ring wave speed estimates; native EONCardio0D steady R export and independent circuit check | Terminal RCR and constitutive properties require calibration; no 0D/1D/3D time coupling |
| 43 | New actual TetGen accelerated full-period synthetic FSI, local solver receipt | Actual CI required; no complete patient cardiac-cycle case without reviewed wall/flap/BC |
| 44 | Loopback-only Streamlit workbench and explicit case execution | Desktop/usability and clinical workflow qualification pending |

## Geometry and cohort
The six previous passing cases (1, 2, 9, 13, 19, 40) and 31 newly passing cases have actual per-mask historical receipts in docs/validation/cta_cohort_history.json, including exact revisions and job/run IDs. Cases 12, 20, 23 initially failed strict Surface validation. Only unused vertex indices are compacted after marching cubes; all oriented triangle coordinates and face incidences are unchanged. Degenerate or duplicate faces still reject with counts. A targeted rerun plus coverage audit must pass, or leave explicit failed case IDs. Full 40-case rerun remains a manual option. Do not reuse these receipts after a material geometry, data or algorithm change without review.

Mayer et al. public expert TL/FL annotations: https://doi.org/10.1038/s41597-024-03284-2 and https://doi.org/10.6084/m9.figshare.22269091.v1 (CC BY 4.0), normalized rehost revision 9362798dc223dcddb3b7db3701fb4301eba2cc5f. Do not upload patient data; only numeric and hash receipts.

## MRI and CFD
DICOM PS3.3 C.7.6.16.2.11 (https://dicom.nema.org/medical/dicom/2025d/output/chtml/part03/sect_C.7.6.16.2.html) and C.8.13.5.13 (https://dicom.nema.org/medical/dicom/2026a/output/chtml/part03/sect_C.8.13.5.13.html): apply a unique linear velocity RWVM to stored values directly, not a second modality transform. Reconstructed encoding directions are LPS unit vectors. Classic or selected enhanced frames grouped by an explicit reviewed JSON specification: reviewed, times_s, frames (three components per phase), optional manufacturer. Each component has records (path and optional zero-based frames), optional direction_lps and optional legacy calibration (reviewed, slope, intercept, units m/s, cm/s, mm/s or rad with venc_m_s). No guessed Siemens/GE/Philips private tag scaling; phase alias removal separate. Requires uniform registered slices and one frame of reference.

Map measured velocity to oriented patch triangle nodes (mesh m, image LPS/mm). With w_i = sum incident oriented area vectors/3 and m_i = sum incident area/3, Q = sum_i w_i dot u_i. On free nodes apply the minimum lumped L2 correction delta u_i = (Q_target-Q) (w_i/m_i) / sum_free |w_j|²/m_j. Fixed shared rim nodes are zero. Enforce reviewed maximum correction and exact discrete signed flux. Export NPZ with local 1-based fluid node IDs, mesh SHA256, times and SI velocities. It is not a native arbitrary-nodal inlet format; native-waveform emits the separate EONSim supported scalar inward samples, with explicit geometric profile and sign reversal.

## Reduced network
network-export SPEC OUT accepts paths_json (existing paths command LPS/mm with points and radii_mm), outlet_tags, density_kg_m3, viscosity_pa_s, explicit wall dictionary keyed by generated branch IDs or wall_default (young_pa, thickness_mm, source), optional native_0d (inlet_pressure_pa, terminal_loads by string outlet tag with R_pa_s_m3 and distal_pressure_pa, optional hr). Exact shared-prefix tree; no snapping or reconvergence. SI R = integral 8 mu/(pi r^4) ds; L = integral rho/(pi r²) ds; C = integral 2 pi r³/(E h) ds; c = sqrt(E h/(2 rho r)). These are idealized local circular thin-ring estimates, not calibrated physiology. 0D native resistance conversion R_native=R_SI*1e-6/133.322387415. No inferred terminal load.

## Workbench
Install optional dependencies: python -m pip install '.[medical,gui]'; add EONMesh separately for mesh/FSI actions. eonmedimage gui --port 8502 binds only 127.0.0.1, disables usage telemetry and uses explicit local paths. No uploader or arbitrary shell. Each action invokes an installed CLI using a fixed argument vector. User must review inputs. Blocking local execution is bounded by timeout. prepare-fsi and run-prepared are separate: recheck case/mesh SHA, quality and explicit config before local solver; refuse overwrite. Execution receipt is not clinical validation. Use a new output directory and keep medical files on controlled storage.

## Validation
New dedicated CI: medical-and-gui (including synthetic DICOM, actual Streamlit runtime), native-cardio0d, full-cycle-fsi. The full-cycle case uses a 16 ms accelerated synthetic pulse with explicit periodic nonzero flow/pressure, 32 steps, reviewed proximal FL cap, joint-smoothing and actual TetGen remesh. Independently audit stage flux balance and inlet cycle integral. This is not a real patient heartbeat or convergence proof. Record actual receipts separately; failed or skipped jobs do not count as passed.
