# MEDIMG-136E-04K cross-receipt gate

This is a read-only follow-up to the primary ring assembly (PR #100)
and independent archive review (PR #101), not another native solve.
It verifies the fixed original fixture, all producer manifest identities,
the three local 2x2 derivatives and global 3x3 scatter, baseline residual,
condition number and independently predicted first linearized candidate.
Agreement is not a nonlinear root or an accepted restart checkpoint.

Run the manufactured tests with:

    python -m pytest -q tests/test_medimg_ring_cross_receipt.py

For actual evidence, after the two producer workflows succeed, dispatch
the **MEDIMG independent ring cross-receipt gate** workflow with their
reviewed run IDs and exact head SHAs. It checks successful producer
metadata and downloads existing artifacts, without native execution.
Alternatively, use the extracted primary ring-assembly directory and
independent report:

    python scripts/verify_ring_cross_receipt.py ring-assembly independent-ring-review.json

The primary directory must contain only report.json and its exact
manifest.json. The output records both report hashes and primary
manifest hash. Local per-entry Jacobian comparison uses absolute
1e-18 and relative 1e-9 in m3/s/Pa; residual uses absolute 1e-20
and relative 1e-9 in m3/s. These compare two reconstructions, not
physical solver tolerances. A mismatch is a hard failure. Source
anchors are intentionally fixture-specific. Do not use this receipt
as evidence of 04L, 04M, 04N, clinical or portable restart qualification.
