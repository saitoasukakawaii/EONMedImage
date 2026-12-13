# MEDIMG-27–34: material PLC and research validation

Base EONMedImage 1d8db91eaddc4e1d693f29f0b3bffd0a4cd5ae9f. EONMesh pinned to merged b5262f83bccc160492383062b050c76909183485; EONSim-new pinned to 9b871e446e9a9c592b371c6e89871a089b44dcd4. No modification of downstream projects or their pending PRs.

| ID | Implemented | Acceptance boundary |
|---|---|---|
| 27 | Shared material PLC, actual EONMesh libigl/CGAL global triangle intersection detection, oriented closed material edges | Triangle complex QA; no clinical geometry guarantee |
| 28 | Joint outer and inner material smoothing with fixed port/solid-end and junction vertices, collision, displacement, per-label volume and signed tet gates | Bounded voxel-derived geometry; no unconstrained optimization |
| 29 | Actual multi-region constrained TetGen, exact preserved facets, component volumes and downstream strict readback | Trusted reviewed PLC; unsupported topology/cavity rejected; no automatic mesh repair |
| 30 | Explicit multi-FL component option, each component's tear adjacency, connected-to-TL report, isolated fluid rejected by FSI path | No automatic repair of branching anatomy or thrombosis model |
| 31 | Pinned public CTA batch, new cases 2/9/13/19/40, SHA and volume/mask/edge gates | Reference reconstruction only, not 40-case predictive segmentation |
| 32 | Real scanner data, corrected SlicerHeart velocities with independent plane quadrature and periodic comparison; explicit cross-software tolerance | Not raw scanner DICOM decoder, not independent clinical measurement accuracy |
| 33 | Nonzero time-dependent pressure and flow, three dt levels of synthetic FSI | Requires solver receipts; short time refinement trend, not full cycle/clinical validation |
| 34 | Explicit reviewed geometry + physics preparation, atomic new case publication, validated EONMesh input and solver configuration | Patient geometry/BC and real patient calculation remain required |

## How to run

`eonmedimage dissection-plc BUNDLE SPEC output.npz` accepts the same boundary_rules as dissection-tet, optional smoothing and tetgen settings. The original lattice boundary rules identify protected faces before remeshing. TetGen region seeds come from reference tetra centroids per material component. All protected triangular facets must survive exactly; each component volume matches to 1e-7 relative tolerance. EONMesh must approve positive cells, topology and exact interface mapping. No silent fallback to voxel tets.

`eonmedimage prepare-fsi BUNDLE SPEC case-dir` requires reviewed=true, explicit boundary_rules, mesher (voxel or tetgen), optional smoothing and a physics object with density, viscosity, solid_density, young, poisson, dt, steps, pressure and inlet. The output includes a mesh directory, case.yaml, and qualification.json state PREPARED_NOT_SOLVED. Review all constraints and geometry. Run EONSim separately. No patient properties are inferred from anatomy.

## Public source provenance
- Mayer et al. (2024), https://doi.org/10.1038/s41597-024-03284-2, original https://doi.org/10.6084/m9.figshare.22269091.v1, CC BY 4.0; normalized reference masks from https://huggingface.co/datasets/MedOtter/Aortic-Dissection-Graz, revision 9362798dc223dcddb3b7db3701fb4301eba2cc5f. Verify each pinned file SHA256 and do not discard failed cases. Do not re-run case 1 as new evidence.
- SlicerHeart / JolleyLab, https://github.com/JolleyLab/slicerheart_4dflow/releases/tag/TestingData, rev002 licensed CC BY 4.0 according to release manifest; package commit 115e04a34d53052667780d7d7f336d099f3abdcb. Only one de-identified scanner case, corrected LPS velocities and reviewed plane region; upstream loader verifies released files. EONMedImage performs interpolation and quadrature, compares same-sampling reference curve (3% peak-normalized error gate). Independent reference volumes, if present, are reported separately, not used as a clinical accuracy certification. No patient images, geometry or identifying data committed; only aggregate metrics.

All runtime acceptance statements require actual CI logs. Do not label an unrun or failed qualification as passed. The prior zero-load EONSim run remains historical evidence, not nonzero-load verification.

## First executed qualification and inlet correction

At 881367a, the actual CGAL/TetGen and workflow suite passed 5 tests. Joint smoothing moved 96 exterior and 96 internal nodes with maximum displacement 0.0827535 mm and label volume change 1.17860%; all 1456 material faces passed CGAL. TetGen retained all 1456 facets, 6 material components, 320 interface nodes, 3155 Tet4 and minimum mean ratio 0.2075366. Five new CTA cases (ten masks) passed reconstruction gates, max volume error 0.351715%. At 037f2d1 the real corrected MRI comparison passed 23 planes, max peak-normalized discrepancy 3.189865e-7; 9 cvi42 reference comparisons were reported (max absolute difference 2.01806 mL). Sources and numerical artifacts: https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49107489412 and https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49107614274. These receipts qualify their exact commits.

Initial loaded FSI at 881367a failed correctly on the shared flap-rim constraint: a single rectangular inlet profile spanned both separate lumina. The revised synthetic geometry closes the proximal FL with solid and imposes a smooth, time-dependent flow only on the rectangular TL. Pressure and inlet waveform start at zero; the preparation stage verifies actual inlet patch nodes, profile values on shared rim, direction and nonzero discrete normalization before publication. The native constraint check is retained; no solver tolerance or physical constraint is relaxed. Failed solver stdout is now included in CI logs. Nonzero qualification requires actual new evidence.
