# MEDIMG-101–102 and 106 (reference mechanics): independent modal analysis

## Actual earlier native evidence

PR #34 at de6b5ec6dfbedbe78e0906c16362cf20ac3f2f0f, workflow run
49132710448 and job 151139330253, completed successfully. The changed
circumferential-support variant stopped at 4 complete beats. Full-state
scaled consecutive-beat errors were 42.311663532289415,
0.3652790570077655 and 0.040024253853854885 (two consecutive passing
comparisons required). Peak axial angle was 9.10818563498951e-8 rad
against the previously reviewed 1e-5 rad gate. Artifact 16684747769
contains the corresponding raw results and receipts; this records
the CI-reported audit outcome, not a new independent replay of its
original mesh bytes. The normal-only experiment remains a negative
result. No extra native run is needed to establish these facts.

## Independent reference model

- 101: assemble a small-strain, isotropic, reference Tet4 solid tangent
  and consistent mass in SI, independently of EONSim's production kernels.
  Solve the constrained symmetric generalized eigenproblem K phi = lambda
  M phi, report numerical nullspace and axial mass overlap.
- 102: distinguish bulk rigid modes, normal-only face supports, and the
  added nodewise circumferential support. A planar facet normal differs
  from the nodal radial direction: normal-only support can have nonzero
  projected axial stiffness even without the added tangential restraint.
  Do not assume exact nullity on a polygonal tube.
- 106 (reference precursor): project the normal and circumferential
  foundation onto an admissible infinitesimal axial rotation q.
  The effective moment of inertia is I = q^T M q; projected stiffness
  is k = q^T K q; damping is c = q^T C q. The Rayleigh estimate is
  sqrt(k/I) and the one-coordinate damping ratio is c/(2 sqrt(k I)).
  Evaluate a fixed, explicitly labeled multiplier sweep (0, 0.25, 1, 4)
  of the reviewed circumferential coefficients. This is not a native
  coupled sensitivity sweep, parameter fit or evidence of periodic stability.
- 103/109 (support-only precursor): provide reference support restoring
  forces, moment about the axis, spring energy, damping loss rate and
  virtual power; tests check that the moment equals q^T F. The fluid-solid
  traction and complete native angular momentum/energy budget are absent.

Use the original source-complete local synthetic fixture (not a
reconstructed replacement for missing historical mesh bytes):

    python scripts/active_reference_modal.py active-offline/inputs

The reader verifies the ALE/source manifest and binds the result to the
fixture, ALE manifest and solid mesh hashes. It uses the reviewed fixed
normal constraints, tag 14 support and material parameters. NumPy, SciPy,
meshio and the matching installed EONMesh contract are needed for this
CLI. Dense diagnostics are limited to 256 solid nodes. The unit tests
use analytic skew tetrahedra and reference triangles, with no native solve.

## Remaining qualification

The native nonlinear prestressed tangent, coupled fluid/ALE/solid
Jacobian, interface traction and work, consistent angular momentum
observations, independently measured time-step and grid convergence, and
a coupled Floquet or equivalent perturbation analysis are not supplied
by this reference model. MEDIMG-103–105 and 107–110 remain open, and
MEDIMG-106 requires a separate reviewed native parameter study if needed.
Do not treat the reference eigenvalues as the eigenvalues of EONSim's
full coupled discrete evolution operator. Do not re-run already validated
native cases merely to fill an acceptance table.
