# MEDIMG-103–105 and 109: native first-window discrete interface and axial action

PR #43 supplies the independent P1 continuum traction and endpoint ALE
trace observer. The new work is deliberately separate: native weak-form
residual operands are not interchangeable with continuum Cauchy traction.

## Native diagnostic extension (opt-in, pinned source)

Apply the existing EONCardioCoupling external-window overlay and the
MEDIMG circumferential support overlay to EONSim-new at 04eaf9c7, then
apply patches/eonsim-axial-action-audit-04eaf9c7.patch. Existing default
native behavior and projection-mode verification are unchanged.

The selected positive physical step is enabled with
`-fsi_matrix_free -fsi_axial_action_step 1 -fsi_power_audit_step 1`.
This is restricted to conforming elastic dual-domain external BE with
no independent RCR/inlet velocity, and the exact matrix-free path.
It must not be enabled in production runs merely to collect logs.
For the reviewed x-axis through the origin, prescribe the reference
solid velocity direction q = (0,-Z,Y) at independent solid DOFs.
The existing reduced slot map propagates the shared fluid velocity
and BE mesh displacement variations; independent fluid/mesh interior
directions are zero. This is one admissible Newton-space direction,
not a global rigid rotation of the complete fluid state.

The observer exports, per rank and native trial, the global row base
state and direction, matrix-free Jv, exact assembled element action,
central residual-difference action, physical trial/test map,
reference solid direction identity, and raw element operands at
q +/- 1e-6*v. The accepted generation descriptor selects the trial
that was committed by the outer coupler; do not use a rejected trial's
CSV files as the accepted result.

## Independent verifier

`python scripts/active_native_discrete_audit.py active-evidence active-work active-window --ranks 1`

This reads the verified original mesh/configuration, accepted ledger,
native generation, and raw rank shards. It independently enumerates
the conforming active physical slots and constraints, aliases shared
velocity rows, excludes mesh trace test rows, checks direction and
state identity, reconstructs every element test contribution, and
compares the reassembled actions with the recorded native action.
Relative acceptance thresholds are 1e-11 (assembled) and 5e-7 (central).
These match the existing native projection-action verification
thresholds, not a newly fitted convergence tolerance.

For the accepted BE endpoint, the existing native signed power
operands are independently reduced with compensated summation.
The fluid-on-solid weak load is minus the fluid residual; the solid
required load is the structural residual. Their current-coordinate
moments and free interface residual moment are reported, along with
the signed power difference. Constrained reactions are not erased
from the raw loads. No new moment tolerance is invented; the moment
is diagnostic, not a global angular momentum certificate.

The dedicated CI builds the pinned native dependencies and exercises
one **new** accepted phase with the diagnostic enabled. It does not
repeat the already passed full-cycle circumferential qualification.
Raw synthetic source and selected generation/diagnostic bytes are
retained as artifacts. Unit tests use manufactured operands only.

## Remaining gates

The first-window native build and numerical result must pass before
claiming native Jv parity. The observer is restricted to one reviewed
direction at one accepted window: multi-phase, multi-direction and
full time-dependent discrete stability remain open. Stage-level ALE
GCL, complete energy/angular momentum balance including outer wall
support and port contributions, coupled sensitivity, time-step and
mesh refinement, and periodic perturbation/Floquet analysis are not
certified here. No patient data or physiological calibration.
