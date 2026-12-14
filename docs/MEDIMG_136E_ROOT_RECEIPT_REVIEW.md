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

The output is a receipt-level cross-check, not independent reconstruction
of all raw 0D/1D/3D state fields or proof of the exact Newton direction or
line search. It checks reported native flux against the recorded physical
audit; the latter is not re-derived by this tool. Neither restart,
periodicity nor production/clinical qualification is claimed.

Local manufactured regression: 9 passed. The tested Git blob identities
are 7ae55696aa7f4310fa742a139fbdc150124d4057 (script) and
9e9f3ba38797957f436646dba7082fec56d9304e (tests).
Real producer evidence is pending at the time of this commit.
