# MEDIMG-106–110: frozen synthetic active study and offline mechanical diagnostics

The previous circumferential native full-cycle result (run 49132710448)
passed after four beats. Its artifact omitted some exact source bytes.
The new study does not silently reconstruct a substitute or rerun that
accepted result. PR #49 native first-window axial action qualification
is independent of this study and remains a separate gate.

## Matched one-factor arms

The baseline must be the reviewed 8-cycle maximum, 128 phases per
0.8 s cycle, normal support unchanged, circumferential stiffness
2000 Pa/m, damping 100 Pa s/m, axial spacing 20 mm. Each arm modifies
only the listed factor, and freezes the complete file inventory, native
binary SHA-256, rank count, all other physics/solver settings and
the original 1D source bytes.

- 106: half/double stiffness (1000/4000), half/double damping (50/200).
- 107: 64/128/256 phases (12.5/6.25/3.125 ms nominal windows).
- 108: 20/10/5 mm axial mesh spacing at fixed 8-sided cross-section,
  radial/solid layer counts, port geometry and 1D mesh. This is axial
  refinement only, not isotropic or circumferential shape convergence.

Prepare and check without native execution:

    python scripts/active_matched_study.py prepare BASELINE STUDY --binary-sha256 BINARY_SHA256 --ranks 1
    python scripts/active_matched_study.py check STUDY --expected-sha256 PLAN_SHA256

Store the returned plan SHA-256 separately as the trust anchor.
This is internal consistency verification, not proof of origin without
an independent digest. The actual executable identity is matched by
hash, not an assertion that different compiler/runtime builds are equivalent.

The output directory is separate from the immutable study. Use one
operator-controlled invocation per arm/beat:

    python scripts/active_matched_study.py step STUDY OUTPUT stiffness-half NATIVE_EXE --mpiexec MPIEXEC

The existing immutable journal runs at most one further beat or
publishes a finished archive. Existing complete archive evidence
is reused, and unpublished attempts require diagnosis before continuation.
For the baseline, recover the exact prior archive and its journal
identity first: place archive/ and identity.json in OUTPUT/evidence/baseline.
If the old archive is incomplete or has a different binary/rank identity,
it cannot count as matched evidence. A new baseline requires an explicit
--allow-baseline flag; do not use it merely to fill a table. No automatic
scheduler submission is included.

## Independent review

    python scripts/active_matched_review.py STUDY OUTPUT --expected-sha256 PLAN_SHA256

Replays each available archive's existing full-state and torsion gates
before comparison. Missing, invalid and nonconverged arms are retained.
Compare the third complete beat separately from each independently
converged final beat. For nested phase grids, pressure uses matched
endpoint samples; port flow is a time-bin average, so fine bins are
conservatively averaged rather than point sampled. Report per-channel
RMS/max differences and apparent three-grid order only for decreasing
and aligned difference vectors. No numerical-error acceptance threshold
is invented; no full-field cross-mesh convergence or asymptotic order
is certified.

## Mechanical observer (109 precursor)

    python scripts/active_mechanical_observer.py OUTPUT/evidence/baseline/archive

Compute exact P1 kinetic energy, linear and angular momentum from
the accepted endpoint fields with consistent Tet4 mass weights:
current fluid volume and reference solid mass. Independently reconstruct
normal and circumferential support spring energy, damping and endpoint
power. For consecutive endpoints separated by exactly one accepted BE
window, report the support identity

    W + Delta E + dt D + (k/2) Delta d^T H Delta d = 0

where the last term is BE spring numerical loss. Missing initial and
intermediate substep fields are explicitly unavailable, never imputed.
This is not a full mechanical energy or angular momentum balance:
native traction, constrained reactions, fluid viscosity/stabilization,
port contributions, time integration and other domains are still needed.

## Verification scope (110)

Focused CI generates and validates all nine exact synthetic source
variants with pinned EONMesh and exercises manufactured waveform and
mechanical identities. It does not launch a native solve, repeat a
previous accepted full-period run, or claim convergence of any new
arm. Full native sensitivity, stage GCL, energy/torque closure, full
space/time error limits and perturbation stability remain separate
unmet scientific gates. No clinical or patient claim.
