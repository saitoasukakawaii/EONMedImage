# MEDIMG-136E-04K–04N: retained native ring closure and continuation

## Gate sequence

04J (#99) must first qualify the real native 1D response. No artifact
from a queued, failed or different producer is accepted.

04K independently replays the nine raw 0D endpoint traces, nine 1D
Hancock/finite-volume traces and nine retained 3D HDF5 generations.
The 0D/3D producers are the already-qualified runs 49270415565 and
49241448088, anchored to their recorded manifests; the 1D producer's
successful run, exact head and independently reviewed manifest digest
are required. Recompute every paired engineering screen, then assemble
the same-source global residual and full 3x3 pressure Jacobian with
both local cross terms. No native solves are performed by 04K.

04L uses the screened Jacobian for bounded modified-Newton directions,
not a linear residual surrogate. The initial residual is from 04K.
Every new trial pressure invokes the actual native 0D, 1D and 3D
clone-only adapters and independent flux/storage audits; rejected
arms and backtracking attempts remain evidence. The initial trust
radius is 0.25 Pa, at most 8 iterations and 8 backtracks. Require
all three independently reconstructed residuals plus propagated
engineering comparison scales to meet the existing coupling
1e-12 m3/s absolute plus 1e-9 relative flow tolerance and 5e-13 m3
absolute ledger floor. Reject unresolved linear systems and never
publish a partial pressure vector. The fixed-Jacobian variant is
explicitly modified Newton, not a proof of quadratic convergence.
No physical tolerance is weakened. Native candidates remain detached.

04M requires an actual newly evaluated 04L root. Reconstruct the
detached outer envelope from the audited native 0D macro endpoint,
1D checkpoint and work history, and exact 3D checkpoint descriptor
and generation. Check the original first-window inventory and
cumulative drift budget; preserve all original source bytes.
Use the existing pinned native Coupler to restore the envelope and
advance two new phases (2->4). This continuation uses its original
native coupling algorithm, not repeated 04L modified-Newton iterations.
Audit each accepted ledger and the full phase state independently.

04N makes a separate copy of that exact seed and partition, advances
2->3, exits, then starts a new native process restoring phase 3 and
advances 3->4. Compare every raw accepted ledger and phase observation,
junction pressures, complete 0D/1D checkpoint bytes, normalized
3D descriptors and all native HDF5 state datasets. Check immutable
seed/partition and intermediate generation hashes. Only the new
continuation is repeated for this required restart equivalence test.
Do not infer native restart success from manufactured tests, hashes
alone or an old trajectory. Same-rank exact continuation is not
portable restart, multi-rank validation, periodic convergence, native
instantaneous DAE consistency or clinical qualification.

The PR's manufactured CI covers the numerical control layer. The
native qualification workflow requires the approved 1D producer
anchor after 04J and a checkout containing its source. Its actual
native output is mandatory before claiming 04K–04N acceptance.
