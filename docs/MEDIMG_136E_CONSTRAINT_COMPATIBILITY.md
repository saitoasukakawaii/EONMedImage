# MEDIMG-136E-01/02: cap-constraint compatibility and left-null diagnostics

MEDIMG-136C retained four incompatible cap/divergence targets. This
development diagnoses the obstruction without changing the physical
targets, the existing projection solver, or any native checkpoint.

For A delta = b, M = L L^T (positive-definite kinetic metric),
write W = A L^(-T), D = diag(||W_i||_2) on the nonzero rows, and
C = D^(-1) W, h = D^(-1) b. The truncated SVD C = U S V^T uses the
same relative rank threshold 1e-11 and residual threshold 1e-9 as
the existing projection. Singular values close to the cutoff are
explicitly classified as ambiguous, not accepted. A zero row with
a nonzero target is an exact incompatibility.

For a resolved rank r the range defect is e = (I - U_r U_r^T)h.
An incompatible system may have a numerical left-null obstruction
y = e / ||e||. Report the normalized transpose-action norm and
target action y^T h; the witness is flagged only when both checks
support it. A discarded small singular mode is not an exact null
mode. Also record the truncated-SVD residual used for comparison
with the existing projection decision, singular spectrum, left and
right nullities, original row targets, scales and physical-unit
range defects. Do not mix physical row units into one unscaled norm.

The focused offline workflow reuses the retained ALE projection
(run 49203992861) and cap projection (run 49217781088).
It checks source and artifact identities, reconstructs the four
geometry-stage constraint matrices and targets, and requires the
new diagnostics to agree with the retained decisions. Incompatible
arms remain negative records. It publishes a hash-bound report and
manifest. Manufactured tests cover compatible redundant rows, exact
zero-row obstruction, ambiguous rank, metric errors, row scaling,
and the previously manufactured compatible cap stretch.

This is an obstruction diagnosis, not geometry repair. Passing
CI does not imply a feasible perturbed 3D restart. A new geometry
direction or joint geometry/velocity solve must satisfy the
original volume, cap flux, matching trace and divergence conditions
before any native DAE restart is attempted. Neither a least-squares
velocity nor widened acceptance thresholds may be used to replace
an incompatible target.
