# MEDIMG-136E-04L independent root receipt review

This follow-up reviews the actual candidate receipts from PR #100
without importing the production exchange code, rebuilding native
solvers or repeating accepted simulations. It is separate from the
04K raw archive review (#101) and cross-receipt gate (#102).

Run local regression:

    python -m pytest -q tests/test_medimg_ring_root_receipt.py

After the original producer has supplied the real retained assembly and
Newton artifacts, extract the reviewed archives and use their independently
recorded manifest digests:

    python scripts/verify_ring_root_receipt.py ring-assembly ring-newton --assembly-manifest ASSEMBLY_SHA256 --root-manifest ROOT_SHA256

The read-only check binds the exact fixture and both package inventories,
all native candidate manifests, three domain identities and port orders,
actual pressure commands, raw native flux receipts and recorded audit
operands. It reassembles every history residual and comparison scale
with the original flow and volume closure tolerances, retains rejected
arms, verifies bounded distinct candidate commands, and requires a
unique newly evaluated closed final candidate.

The verifier also scatters the screened local blocks into the full 3x3
Jacobian and checks the baseline residual. It independently replays the
fixed-Jacobian Newton trajectory, including singularity rejection, the
0.25 Pa trust radius, the full dyadic backtracking schedule, geometrically
skipped commands, strict residual improvement (or actual closure),
and the prohibition on any further trial after closure. Replayed
pressure commands have only a floating-point roundoff allowance;
the physical flow and volume gates are unchanged. Differences in
arithmetic exactly on a trust/duplicate boundary may fail closed.

The output remains a receipt-level cross-check, not independent
reconstruction of all raw 0D/1D/3D state fields. It checks reported
native flux against the recorded physical audit; the latter is not
re-derived by this tool. Neither restart,
periodicity nor production/clinical qualification is claimed.

Local manufactured regression: 17 passed. The tested Git blob identities
are 56163fdab985fe946b08472d3d3e3ee10237bb84 (script) and
0fc55b85c878dd1568556480ce1769931cc6e77c (tests).
Real producer evidence is pending at the time of this commit.
