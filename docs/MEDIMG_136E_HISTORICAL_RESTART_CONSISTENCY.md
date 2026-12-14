# MEDIMG-136E-05A: historical ledger consistency diagnostics

This read-only precursor consumes the pinned 136D joint evidence (run
49223731879), the retained low-dimensional chart and the retained ALE
projection. It is restricted to the eight previously qualified frozen-3D
detached source candidates. It neither advances nor modifies a native model.

Replay the original ledger with the existing volume, pressure-work, storage
and continuity tolerances. Require the reviewed three-junction ring, exact
accepted time coverage from zero to the source snapshot, and independent
physical source inventories bound to the recorded terminal inventories at
the previously reviewed source-binding tolerances.

For each domain define the signed historical storage residual

    R = V_final - V_initial - sum(all accepted inward port volumes).

The residual decomposes into the sum of within-window storage residuals
and the sum of interwindow inventory gaps. Keep the reconstruction error
between the physical source and recorded terminal inventory distinct
from the candidate's change relative to that physical source. Report
the independent cumulative port volumes and signed held-pressure work
at each junction; work is not total mechanical energy.

For a detached candidate, compute only the hypothetical change in the
cumulative and final-window residual if the terminal inventory were
substituted in the arithmetic. Require the existing stricter per-domain
and combined inventory conservation gate. A globally cancelling
cross-domain transfer is not authorized. Report whether hypothetical
last-window residuals are within the original storage budget, but do not
treat that diagnostic as an accepted new ledger window.

The audit verifies the common source generation, exact pinned joint
manifest, frozen geometry and terminal adjacent fields, and publishes
source hashes and an output manifest. No endpoint flow is multiplied by
a past interval. No historical flux, pressure, work, substep or
checkpoint is rewritten. Passing this diagnostic would establish only
historical arithmetic consistency, not new coupled history, momentum
or pressure equilibrium, native DAE restart, clinical validation or
Floquet qualification. The CI workflow is prepared for subsequent PR
validation; no previously verified native solver case is rerun.
