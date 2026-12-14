# MEDIMG-136A: native 1D conservative interior restart precursor

This optional research overlay targets EONCardio1D
7b446c23290821bd0c92e03e1230971c8901f780 plus the exact reviewed
EONCardioCoupling fb4419b0b3e56a053c5d061953e454108e3a92c3
checkpoint overlay. It does not silently substitute the latest upstream
solver. The previously verified chart is recovered from PR #78, run
49204212704, artifact 16714268183; no previously accepted 3D FSI window
is recomputed. Source and chart hashes are verified before use.

## State semantics

For the reviewed one-vessel, two-pressure-port, elastic arterial case,
only interior FV area and flow may be replaced. Both terminal-adjacent
cell values stay exactly unchanged. Positivity, finiteness, subcritical
cell states, and separate 1D volume conservation are required. The
source is cloned, not changed. Using the native immutable geometry and
constitutive law, recompute current U=Q/A, wave speed, maximum |U|+c,
native volume and accepted CFL limit; preserve the accepted clock.

The pinned Euler update computes current U and c. Pressure and WSS
are lazy diagnostic snapshots; slopes, half-step MUSCL-Hancock states,
and terminal stars belong to the last accepted substep. Retain these
historical bytes, do not fabricate a previous time level. The pinned
VesselPlan reconstructs the slopes and half-step predictors, then solves
terminal stars, before flux use on the next trial. The overlay rejects
viscoelastic, venous, dynamic-pressure and tracked-compliance cases.
The resulting checkpoint is a research impulse, not a claim that its
old diagnostics are newly sampled pressures or that prior history is
physically consistent with the perturbed current state.

## Qualification

A focused native CI builds the standalone 1D library, without PETSc
or the 3D solver. It restores the original retained native checkpoint
byte-exactly, applies each of sixteen new area/flow arms from the two
previously verified stages (both signs and amplitudes), restores each
fork byte-exactly, advances a new small isolated 1D trial with the
previous prescribed port pressures, checks volume balance, and rolls
back exactly. Negative cases exercise end-cell changes, nonpositive
area, independent inventory changes and nonfinite flow.

The Python audit independently verifies candidate fields, preserved
caches/clock, the arterial wave-speed ratio c_new/c_old=(A_new/A_old)^1/4,
U, CFL and FV volume, and the trial volume balance. It records original
source identity, binary hash in CI, fork bytes and per-arm evidence.
Actual native qualification requires a passing run; manufactured
tests alone are insufficient.

## Explicit limits / next steps

- No cross-domain inventory redistribution or 0D checkpoint injection.
- No reconstruction of historical integrated work or quadrature history.
- Fixed terminal adjacent cells are not a proof of unchanged characteristic
  star states after a new trial.
- No coupled pressure/momentum DAE consistency, 3D ALE restart, periodic
  reference orbit, whole-period return operator, or Floquet claim.
- MEDIMG-136B requires native 0D fork policy and coupled interface/history
  consistency before the three-domain propagation gate.
