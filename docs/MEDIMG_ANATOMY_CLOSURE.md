# Anatomy closure: MEDIMG-13/14/18 follow-up

This stage adds a segmentation-derived, voxel-exact reference complex, not a production-quality geometry, wall-thickness reconstruction or patient FSI solver.

* Candidate tears are connected components of the explicitly reviewed combined lumen minus the separately labelled TL and FL. Reject overlap with flap and any residual component that does not touch both lumina. Names are deterministic candidate IDs, not inferred proximal/distal semantics. Raw CTA detection remains unqualified.
* The dissection bundle checker requires the exact file set, SHA-256 checks, canonical relative paths, no symlinks, correct schema and geometry role, and rederives the report from the stored anatomical masks. This does not certify that an independently altered OBJ is suitable for meshing.
* Each differing six-neighbour voxel pair contributes a single quad triangulated with one diagonal, shared global integer-lattice corner indices and physical LPS/mm coordinates. A reflected direction reverses triangle winding. Faces point from minus (lower-index) to plus (higher-index); the selected fluid-solid subset is oriented fluid-to-solid. Contacts between different fluid labels remain internal material annotations; they are not fluid walls. Thrombus is a separate category, not silently treated as elastic wall.
* The NPZ contains points_mm, triangles, minus_label, plus_label, axis, fluid_to_solid_triangles and metadata_json. It preserves the voxel geometry exactly and supports independent area checks. Cropped boundaries are exterior; no port or constitutive model is inferred. Non-manifold corner/edge contacts, resolution limits, smoothing, conforming tetrahedralization and EONMesh handoff for complex patient FSI remain open. No automatic EONSim recipe is generated.

## Run
```bash
eonmedimage dissection-phantom output/dissection
eonmedimage dissection-check output/dissection
eonmedimage dissection-interfaces output/dissection output/interfaces.npz
python -m pytest -q tests/test_anatomy_closure.py
```

The existing dissection JSON accepts either explicit tears or a combined_lumen path (not both). Input paths are local; all masks must share the same image grid. The analytical tests cover two rectangular adjacent voxels with 2×3×4 mm spacing, rotated and reflected axes, both normals, exact interface area, independently specified phantom tear areas, file tampering and CLI export. Existing v0.2.0 tests are retained. No patient data is included.

## Prior accepted baseline

PR #1, commit 9ca616fcc7b1f39b5341197abb2d24e132ee099a, passed all seven push and pull request CI jobs: https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49095983110 and https://github.com/saitoasukakawaii/EONMedImage/actions/runs/49095988893. Merged as 30c9082fa77a291f7244f17cd81c5106f78520a9. These receipts qualify the baseline at that commit, not the later changes.
