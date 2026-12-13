# AI-86–90: dissection-specific annotation and candidate quality audit

Use the unified CLI (the original entrypoints also remain available):

    python -m eonmedimage.ai_pipeline interactive --help
    python -m eonmedimage.ai_pipeline dissection-research coverage dataset.json declarations.json audit.json
    python -m eonmedimage.ai_pipeline dissection-research candidates labels.npz envelope.npz policy.json candidates.json

## Annotation coverage
declarations.json has exactly schema (eonmedimage.ai.dissection-coverage.v1),
class_ids (distinct positive integer labels for true_lumen, false_lumen,
flap, tear, wall, thrombus), cases (exact dataset case IDs) and
min_positive_groups (train, validation, test, each with a nonnegative
integer for every class). Use an explicitly justified threshold; zero
does not demonstrate positive examples or training adequacy.

Each case declaration contains reviewed=true (operator declaration,
not a signature), image_sha256, reference_sha256, and states (all six
classes). Each state is present (exhaustive positive), absent (explicit
confirmed negative), unknown (not annotated), or partial (positive
voxels exist, but not exhaustive). The first and last require actual
label voxels, absent and unknown require none. Incomplete groups do
not qualify as complete positive or negative groups. Empty splits,
incomplete declarations, and insufficient positive groups block the
requested exhaustive-coverage gate. Duplicate numeric images and
changed reference bytes are rejected. Do not infer states from a zero
label count. The check is not a declaration of clinical ground truth.

This is especially relevant to the public Graz TL/FL study: its
missing flap, tear, wall and thrombus references are unknown, not
negative supervision. No training or retrospective threshold adjustment
is initiated. The existing annotation assembly and fully annotated
coverage workflows remain available.

## Candidate quality
policy.json has exactly tl_id, fl_id, max_gap_mm, balance_mm, max_voxels,
max_surface_voxels and external_masks (a map containing optional wall
and/or thrombus mask paths; use {} if neither is supplied). The envelope
must be supplied by the operator on the same LPS grid. Existing
thin-flap gap and direct TL/FL contact algorithms produce candidate
diagnostics, never proven anatomy. Wall/thrombus are externally supplied
proposals, not automatically detected. Record label overlap, envelope
violations, face touches, connected components, voxel and reconstructed
surface volumes, and surface edge-manifold quality. The padded crop
budget limits surface grid size, not peak memory or triangle count.
A face contact patch area is not a smooth tear opening area. For an
explicitly reviewed tear and plane use the existing measure-tear and
describe-tears tools with operator approval.

No automatic repair, annotation, model selection, review or solver run
occurs. Empty candidates do not prove absence; a closed surface does not
prove valid anatomy. Save the printed archive SHA locally. Pass
--verify-sha256 SHA to rederive the report without overwriting it. The
coverage command exits 2 for unmet declarations/coverage; the candidate
command exits 0 when diagnostics are recorded, NOT when anatomy passes.
All data, hashes, coordinates and reports stay local. No clinical use.
