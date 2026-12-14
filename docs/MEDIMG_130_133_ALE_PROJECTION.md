# MEDIMG-130–133: reference ALE extension and finite-volume kinematic projection

Stacks on the #71 independent kinematic chart. The implementation
uses retained native step-one evidence from #49, not a new FSI solve.
The pinned EONSim revision 04eaf9c7 constructs the scalar Laplace
mesh stiffness on the reference geometry and tests absolute mesh
displacement. Its alternative FsiStepMeshElasticity law uses frozen
accepted gradients and displacement increments. This implementation
explicitly supports the former only; the latter is not silently
approximated by scalar Laplace.

## 130–131: separate history/velocity and harmonic mesh extension

Write the independent geometry chart as interior ALE and solid
history coordinates. Assemble the P1 reference stiffness using
K_e=V_e grad(N) grad(N)^T and the exact shared displacement aliases.
Solve K_II E_I=-K_IS with the reviewed fixed-normal constraints and
natural tangential components. Check positive definite interior
stiffness and the free residual. The extension acts on increments;
preserving the accepted absolute free residual is not a claim that
the baseline had an exact zero residual. No pressure or reduced
Newton history is edited.

## 132: finite volume repair

The geometry extension E maps independent solid history increments
to the joined geometry chart. Compute the total current fluid volume
and its exact first derivative from Tet4 geometry. Project a reviewed
direction to the nullspace of dV/dg * E. Correct each sign of that
direction by a scalar amount along the nonzero extended volume
gradient. Each iteration preserves the Laplace extension, prescribed
displacements and matching traces, checks positive fluid and solid
determinants, and uses a bounded backtracked Newton step.
The tolerance is explicitly 5e-13 of source volume (not mathematical
exact equality or a new native conservation acceptance criterion).
The correction is limited to 25% of the primary amplitude.
Interior-only mesh motion cannot repair enclosed volume with fixed
boundary geometry; the correction acts through solid/interface history.

## 133 precursor: velocity kinematics on the new geometry

Use a P1 consistent kinetic metric: current fluid volume and reference
solid mass, with shared velocity aliases counted through both domains.
Compute the minimum metric correction satisfying the accepted per-cell
divergence on the new geometry and unchanged normal velocity at the
cap nodes. Row-normalized SVD checks the constraint rank and rejects
inconsistent targets. A stabilized native state need not be pointwise
divergence-free: the target is the original observed divergence,
not an arbitrary zero replacement. Cap areas may change, so constant
normal velocity does NOT prove constant integrated cap flow.
Pressure remains frozen. The correction is not a physical velocity
projection obtained by solving the native momentum/pressure DAE.

## Evidence and scope

    python scripts/active_ale_projection_audit.py prepare PRIOR_ARTIFACT PROJECTION
    python scripts/active_ale_projection_audit.py verify PRIOR_ARTIFACT PROJECTION --expected-sha256 SHA256

The dedicated CI independently reconstructs the exact retained state,
evaluates both signs at 10 and 5 micrometers, and records the uncorrected
and corrected volume defects, ALE residual, correction sizes, minimum
Jacobian and velocity recovery. An inconsistent kinematic velocity
target remains an explicit negative record. The detached NPZ is not
a native restart file. It is checked against independently replayed
operands, with source and manifest identity; no previous result is
rewritten. Manufactured tests check harmonic translation, the volume
derivative, finite correction, positive kinetic metric and incompatible
constraints. Actual retained-state dimensions and results require CI.

The remaining MEDIMG-130/133 native DAE equilibrium, pressure and
momentum recovery, ALE temporal consistency, port history and exact
closed-system inventory correction, MEDIMG-134–135 other-domain
independent state mapping, and MEDIMG-136 native full-period action
are not certified by this work. No clinical or full Floquet claim.


## Follow-up: instantaneous cap flux diagnostic

Successful kinematic recovery now reports the exact P1 face integral
of the physical velocity on both accepted and perturbed Cartesian caps.
For each triangle the integral is its current area times the mean of its
three nodal normal velocities. Outward signs are checked against the
adjacent fluid tetrahedron, independently of triangle winding. The
report separates the geometry-only flux difference from the velocity
repair difference and records the net outward flux change in SI units.
The cap area can change even if all nodal normal velocities are
unchanged; a manufactured transverse stretch demonstrates this.
This is an audit only, not a new flux constraint, time-integrated ALE
inventory correction, or native momentum/pressure equilibrium result.
