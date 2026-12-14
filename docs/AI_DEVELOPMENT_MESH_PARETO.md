# AI-167: development-only segmentation/native mesh Pareto screening

Compare previously prepared alternatives using the independent native
mesh and review-chain auditor. This deliberately does not change
segmentation labels, smooth/remesh existing geometry, rerun a solver,
or use test references for selection.

Spec schema eonmedimage.ai.development-mesh-pareto.v1:
development_manifest, manifest_sha256 (must contain development cases
only), case_id (validation split), baseline (candidate name), candidates
(2–16 named entries, each original, reviewed, handoff absolute paths
plus original_sha256, reviewed_sha256 and handoff_sha256), gates.
Gates: labels (positive reference classes), min_dice, min_mesh_ratio,
max_tetrahedra, max_edit_voxels, max_anatomy_volume_relative_change,
max_mesh_volume_relative_change. Use fixed justified research limits.

    python -m eonmedimage.ai_pipeline.development_mesh_pareto spec.json audit.json
    python -m eonmedimage.ai_pipeline.development_mesh_pareto spec.json audit.json --verify-sha256 SHA

Candidates must share the actual development source/reference, explicit
label mapping, tear identities, physical settings, boundary rules and
native solver configuration. Only preparation choices smoothing,
tetgen and mesher may vary. Independent fluid/solid Tet4 metrics are
read from the actual mesh. Review chain and original segmentation
gate are retained; reviewed Dice must be defined on all explicitly
positive objective classes. Negative cell orientation, volume drift
and cell/edit budget breaches disqualify an alternative.

Pareto objectives maximize the minimum per-class reviewed Dice and
worst-domain minimum mean ratio, and minimize total tetrahedra and
edited voxels. All nondominated eligible alternatives remain visible;
no scalar weights or automatic anatomical decision. A development
reference can influence manual edits, so these scores are not
independent held-out prediction accuracy. Mesh quality is not a
numerical discretization-error or FSI-convergence estimate.

Tests exercise the actual mathematical ranking and rejection logic.
The production reader calls the existing EONMesh audit on provisioned
local prepared geometry. No native remesh or solve was run here.
