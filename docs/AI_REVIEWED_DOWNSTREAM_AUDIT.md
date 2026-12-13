# AI-77–80: review-linked downstream sensitivity audit

This read-only workflow extends the original-grid diagnostics with a
separate pair of explicit reviewed dissection variants. It verifies the
original-to-reviewed edit chain, reconstructs the reviewed voxel
anatomy/tear-contact metrics, independently checks existing EONMesh
prepared bundles and recomputes basic Tet4 statistics from serialized
fluid and solid meshes in SI. It then reuses the existing independent
FSI history sensitivity checker if both native executions are supplied.
No solver, mesher, inference, or annotation is launched by this audit.

Use the existing pinned compatible EONMesh and meshio runtime. Supply a
local spec.json with keys baseline, variant and gates. Each arm requires
original (uncorrected evidence directory), reviewed (one-step explicit
review_existing output), handoff (prepare_reviewed_fsi output), and
optionally execution (qualify_fsi output). Gates must include the same
positive max_mass_m3_s, max_inlet_error_m3_s and max_residual for both.

    python -m eonmedimage.ai_pipeline.downstream_audit spec.json audit.json

The same source, reference fingerprint, label vocabulary, anatomy map,
complete meshing/preparation policy and solver configuration must match.
The reviewed masks must differ. For a pair with both executions, the
existing FSI comparator also requires the same solver and time grid.
No execution is a distinct not-solved state; a missing counterpart or
failed history check is not numerical acceptance. Archive verification
uses --verify-sha256 with the externally saved archive checksum.
The command exits 2 unless both numerical histories were checked.

Voxel face contact areas are not smooth tear orifice areas. Native mesh
mean ratio is calculated as 12*(3*abs(V))^(2/3)/sum(edge_length^2).
Negative orientations are reported separately; EONMesh strict topology
and quality checks are mandatory. Mesh differences are not a grid
convergence study. The measured response combines raw segmentation,
manual edits and discretization effects; these are not identified
causal contributions. The audit checks existing artifacts and hashes,
not a fresh remeshing reproduction or authenticated review signatures.

Graz TL/FL alone does not provide independent flap, tear or wall
references. Do not manufacture these labels or claim AI-to-patient-FSI
validation from the existing two-label study. Use separately reviewed
research anatomy with explicit full label semantics. Clinical validation
and real paired patient native computations remain open. Synthetic unit
tests exercise the actual review chain, anatomy and tetrahedron formula;
their native mesh and solver interfaces are fixtures, not a new native run.
