# MEDIMG-19–26 development and qualification

Research-only. The existing accepted MEDIMG-01–18 plus anatomy closure remain on the previous baseline 84457699fd8b0c696c92a920d90c61e33b0e21eb.

| ID | Implementation | Acceptance scope |
|---|---|---|
| 19 | Joint shared-node Laplacian interface smoothing, fixed exterior and multi-material junctions, backtracking | Positive Tet4, minimum mean ratio, per-label volume and displacement gates. Not a global collision proof |
| 20 | Freudenthal six-Tet4 per occupied voxel with exact material connectivity, explicit port rules | Reviewed labels, not raw CTA or smoothed external anatomy; no thrombus constitutive model |
| 21 | EONMesh labelled_tet import and readback, SI export, strict domain topology | New synthetic joint test pinned to EONMesh source c8e7230fd289eb6df9a97a97033c75f14067f01a |
| 22 | VMTK 1.5.2 PyPI wheel, real analytic tube backend test | See CI; no image-path fallback |
| 23 | Slicer subprocess environment isolation and IJK→RAS check; real Slicer 5.12.4 scripted round-trip test | Real runtime test required; blocking UI, no cancellation qualification |
| 24 | Anchored spatial/temporal phase unwrapping, circular per-frame background estimate, SI flux | Itoh local increments < pi and explicit anchors; rejects residue cycles, no vendor clinical calibration |
| 25 | Local reference evaluator, real public reference-mask IO and surface-volume gate | One published case rehost, not learned segmentation, not all 40 cases |
| 26 | Explicit synthetic EONSim case and manually dispatched pinned solver build/run | Actual run receipt required; zero-load smoke, not nonzero-load or patient FSI validation |

## Geometry

Six tetrahedra subdivide every occupied voxel on a common lattice. Each cube face has the same global diagonal on its adjacent voxel. Physical corners are the voxel index minus 0.5 mapped by the image affine. Signed determinant determines winding even on reflected axes. Each interior material face is extracted by exact node identity. The smoothing step is simultaneous, not per-domain; only nodes incident to exactly one material pair and two distinct labels can move. Exterior nodes and junction nodes are fixed. Backtracking enforces a maximum physical displacement, minimum mean ratio, strictly positive volumes and per-label relative volume drift. The exterior remains voxel-stepped, and local checks do not establish global noninterpenetration. Thrombus is explicitly rejected until separate mechanics are defined.

`dissection-tet BUNDLE SPEC mesh.npz` expects JSON with boundary_rules, optional smoothing and max_voxels. Rules contain axis (0,1,2 image index axis), corner_index (integer original lattice coordinate; voxel centers lie at corner index +0.5), labels (1 TL, 2 FL, 3 flap, 4 wall, 100+ tear), tag. Every fluid exterior face requires an explicit inlet or outlet; solid exterior defaults to 14 except explicit end tags 11 and 12. This uses the original image axes and does not guess patient physiological ends. Output NPZ has zero-based connectivity, physical LPS/mm points, anatomical ID 5 for any tear. EONMesh recipe: version 1, units mm, geometry type labelled_tet, path mesh.npz, quality min_mean_ratio. Exported EONMesh mesh uses meters.

## Public reference dataset

Mayer et al., *Scientific Data* 11, 596 (2024), DOI https://doi.org/10.1038/s41597-024-03284-2; original Figshare https://doi.org/10.6084/m9.figshare.22269091.v1. Publication states CC BY 4.0. Expert TL and FL annotations for 40 type-B CTA scans, not expert tear or wall-thickness labels. The original archives are several GB. The smoke test uses two small binarized reference masks (one case) from the explicitly attributed MedOtter rehost, pinned revision and SHA-256, not the original archive. The test checks exact grid/mask IO roundtrip and volume difference between marching cubes and voxel counting, with a predeclared 5% gate. No prediction algorithm is tested here. Only aggregate JSON is uploaded as a CI artifact. Do not upload raw imaging or geometric patient data.

## PC-MRI

`pcmri-unwrap SPEC output.csv` accepts local wrapped phase NPY (t,u,v), binary flow and stationary masks, calibrated venc_m_s, spacing_mm, times_s, and anchors (index, phase_rad after background correction). Phase propagation uses face-adjacent graph edges and principal wrapped difference; global alias ambiguity requires explicit per-component anchors. Reject inconsistent cycles and edges outside the coherence limit. No automatic manufacturer scaling or clinical validation.

## Solver

The manual workflow checks out pinned EONSim-new 9b871e446e9a9c592b371c6e89871a089b44dcd4 and EONMesh, restores locked PETSc 3.23.7, builds the solver, generates a new tiny labelled reference mesh, calls EONMesh build/check/topology and invokes a homogeneous two-step FSI case. It checks readable finite VTU outputs and records a receipt. It is an ingestion smoke only. Do not infer patient flow, pressure, solid constitutive law, or nonzero-load numerical qualification. Separate actual CI receipts are required for all runtime claims.

## Initial remote validation evidence at 70e0aa9

[Push CI 49105151244](https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49105151244): medical/geometry 41 passed, 4 skipped; labelled Tet4 integration 1 passed; real VMTK tube radius 2.059623760137299 mm (reference 2 mm), centerline length 16.004048044103683 mm; public case mask round-trip Dice 1.0 for both masks (IO only). Voxel/surface volumes in mm³: TL 184838.08447265625 / 184507.77227783212, FL 122836.63760375977 / 122571.05966949405; relative differences -0.178704% and -0.216204%. The false lumen surface has two components and is not coerced to one. Both surfaces have zero boundary and nonmanifold edges by edge counts. Slicer first run failed before application launch due to nonexistent Ubuntu package libpulse0t64; corrected to libpulse0. A separate CI receipt is required for the corrected run. Solver smoke is now automatically triggered for relevant PR changes and independently checks accepted steps, times, residual, undeformed Jacobians and fluid/solid output existence. No numerical solver pass is claimed until the actual run succeeds.
