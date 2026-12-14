# MEDIMG-136D precursor: source-bound detached joint candidates

This step composes the already qualified isolated 0D and 1D restart
forks from MEDIMG-136A/B with the retained source-stage 3D state and,
where admissible, the detached cap-flux-preserving kinematic recovery
from MEDIMG-136C. It does not advance any previously qualified solver
case or write an outer/native checkpoint.

## Acceptance policy

- Both source evidence packages must identify the exact same native
  accepted generation, input identities, accepted segment, clock and rank.
  Matching time alone is insufficient. Only the common source stage
  is eligible; the low-dimensional continued stage is not silently joined
  to the source-stage 3D state.
- Verify the low-dimensional and ALE manifests, native fork reports and
  all their listed files, and the cap report and its operand manifest.
  Independently re-audit the retained isolated 0D and 1D trial receipts
  and native fork payloads, including prior history.
- Compose storage perturbations with each interior area or flow
  perturbation at the corresponding sign and amplitude. This yields
  eight detached low-dimensional pairs with unchanged accepted 3D
  geometry/velocity. Do not interpret separately qualified trials as
  simultaneous coupled trials.
- A compatible 3D arm additionally requires fixed pressure and the
  verified ALE geometry, admissible matching trace, positive geometry
  orientation relative to the reference, cellwise divergence and each
  physical cap flux. A rejected 3D arm remains an explicit negative
  record; it is never replaced by an invented perturbed state.
- Independently sum 0D storage, 1D FV areas times cell length and
  current fluid Tet4 determinants divided by six (absolute volume).
  Require each inventory to be conserved separately before evaluating
  the combined inventory. Preserve the existing relative bounds of
  64 machine epsilons in the 0D/1D domains and 5e-13 in the 3D domain.
  Equal total volume cannot authorize cross-domain redistribution.

## Focused evidence

The workflow downloads the exact retained low-dimensional chart
(PR78 run 49204212704), ALE projection (run 49203992861), 0D forks
(PR81 run 49217702789), 1D forks (PR80 run 49217696907) and cap
projection (PR82 run 49217781088). The source remains unchanged.
No native builds or native solver propagation are needed for this
composition audit; the previous native trial evidence is retained.

    python scripts/active_joint_restart_audit.py LOW ALE NATIVE0 NATIVE1 CAP OUTPUT

The result contains a manifest, actual detached SI operands, hashes of
the individual native fork bytes, per-domain inventory budgets and
negative 3D-arm records. Actual CI acceptance is required.

## Explicit remaining gates

This is a detached source-stage candidate composition, not a
simultaneous native checkpoint, coupled DAE-consistent restart,
cross-domain redistribution, pressure/momentum equilibrium, periodic
return map or Floquet qualification. MEDIMG-136E must independently
resolve instantaneous and historical interface/port consistency before
attempting native coupled restart. No clinical validation is claimed.


### Legacy native stdout receipt and current geometry coverage

The first joint replay (run 49222339481) passed its twelve
manufactured tests but failed before candidate composition: the
retained 1D tee receipt begins with native solver initialization
messages, not a JSON document. Verify the standalone strict report
against the exact final serialized JSON in that immutable receipt.
Only the pinned 1D receipt has this legacy exception; malformed,
altered or nonterminal reports are rejected, and every original
file hash and native operand audit remains mandatory.

The retained cap projection from run 49217781088 recorded zero
compatible geometry arms out of four. Preserve these negative
records. A passing composition audit in this case establishes
frozen-3D candidates only; it cannot qualify a perturbed-3D native
restart. Future geometry compatibility work must use explicit
physical constraints rather than widening the acceptance budgets.
