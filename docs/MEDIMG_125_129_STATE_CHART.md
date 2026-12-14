# MEDIMG-125–129: independent kinematic restart chart and retained-state audit

This development depends on the already merged first-window native
action audit (#49), not on a new native solver invocation. The
retained exact source is run 49188002397, artifact 16706908064.

## Independent coordinates (125)
A reduced Newton vector is not the full accepted state. For the
reviewed matching dual Tet4 BE layout, reconstruct separate velocity,
geometry/history and algebraic pressure coordinate maps. Fluid/solid
velocity shares one independent value on the matching trace. ALE and
solid displacement share a history coordinate there. The native ALE
trace *Newton* column instead aliases solid velocity with coefficient
dt; never treat that column as an independent displacement. Verify
the one-to-one canonical mapping to native trial/test row numbers.
Pressure rows are retained as algebraic identities and frozen;
0D/1D state, clocks and coupling histories remain untouched.

## Velocity (126) and geometry (127) constraints
At the accepted current fluid coordinates, assemble the exact P1
per-cell divergence of a velocity increment and zero axial increment
at every cap node. This is a deliberately stricter kinematic condition
than stabilized weak incompressibility. Assemble the fluid volume
first variation sum(V_e grad N_i dot delta d_i) with matched
displacement history aliases and prescribed normal cap displacements.
Do not impose incompressibility on the compressible solid. Row-normalize
the constraints and compute right nullspaces with SVD, explicit
numerical rank tolerance, rank ambiguity rejection, and basis/projector
residuals. This Euclidean chart is not an energy norm.

## Retained native evidence (128–129)
The independent audit replays the original source action/ledger,
binds the accepted HDF5 fields to the original node-major map and
phase sample, compares all active reduced rows, and constructs the
kinematic chart. It audits the three previously proposed affine
velocity directions without solving, retaining both the raw and normalized
projected vectors. Raw membership requires both the constraint residual
and projection error to be at most 1e-10; a failed raw direction is
explicitly recorded as RAW_OUTSIDE_STRICT_CHART, never certified by
the success of its projection. The projected directions must independently
satisfy the original 1e-10 constraint and projector residual gates and
retain rank three. This diagnostic does not qualify the previously
exercised native perturbation as a strict chart direction.
The audit checks both signs of a 1e-8 m and half-amplitude geometry
direction, records exact current volume changes and determinant ratios,
and preserves the original bytes.
A zero first variation is NOT exact finite volume conservation.
The NPZ stores semantic coordinates, scatter maps, constraint
matrices, nullspace bases and one illustrative geometry direction.
Replay uses the retained exact source, verifies bytes and recomputes
the constraint subspaces (basis rotations/signs are not physical
differences). The manifest digest is an external trust anchor only
if retained independently.

    python scripts/active_state_chart_audit.py prepare PRIOR_ARTIFACT CHART
    python scripts/active_state_chart_audit.py verify PRIOR_ARTIFACT CHART --expected-sha256 SHA256

The dedicated CI uses the old source artifact and synthetic prism
tests. It launches no native computation and never modifies a
checkpoint. Until CI reports success, no actual native chart
dimensions or residuals are claimed.

## Unmet MEDIMG-130 and later
This is an independent kinematic chart, not a full DAE tangent
manifold. Arbitrary pressure/geometry mutation may violate
momentum, pressure consistency, ALE extension or exact inventory.
A native equilibrium/constraint projection, independent 0D/1D
history perturbation, complete periodic reference, admissible
multidirection return action and native Arnoldi remain separate
scientific prerequisites. Do not use these diagnostic basis columns
as unrestricted native restart edits.
