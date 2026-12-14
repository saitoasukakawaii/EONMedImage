# MEDIMG-136E-03C: velocity-budgeted wall seed

The retained 03B nonlinear search passed its software verification, but
all four physical arms were rejected before Newton iteration because
their predictor exceeded the existing length or velocity budget. This
step changes the direction selection, not the acceptance budget.

Normalize the rows and velocity/geometry unknowns as in 03. Eliminate
the resolved velocity range, preserving the original ambiguity band,
and construct a conservative orthonormal wall basis Z. It satisfies
the left-range obstruction, the linear volume condition, and the
excluded translations. Ambiguous velocity rank is rejected; ambiguous
wall constraint modes are removed rather than treated as null.

The linear minimum Euclidean velocity response per unit wall amplitude
is T = -(U_scale/L_scale) A^+ G Z. A second SVD of T retains right
singular directions with rates no greater than 80% of the original
velocity rate budget. The right nullspace is retained even when T is
wide. This conservative subspace has a spectral response bound. A
centered fluid displacement map then removes directions with negligible
fluid shape change. The normalized projection of the original seed
onto the remaining subspace maximizes seed alignment within that
subspace. Reject negligible seed overlap, and independently recompute
the physical velocity response and the complete linear residual.
This is not a global constrained optimizer or a minimum kinetic energy
solution.

The full amplitude remains 1e-5 m, and the half amplitude and signs use
the same selected direction. The original nonlinear corrector requires
3*uscale <= 0.25*||v0||, with its existing reference-speed floor and
length checks; the rate limit is ||v0||/(12*amplitude) with that same
floor. Nothing relaxes the nonlinear search, wall displacement bound,
volume tolerance, harmonic extension, geometry validity or final
mass-metric cap/divergence recovery. Only a strictly qualified finite
candidate supplies physical arrays.

The focused workflow reuses the retained ALE projection and the exact
rejected nonlinear artifact (run 49229379466). It verifies the previous
manifest and source generation, reports the previous and new velocity
rates, and attempts the unchanged nonlinear recovery for four new
directions/amplitudes. No native time propagation is repeated. A
passed workflow with zero accepted finite arms remains negative
physical evidence; no native DAE restart or Floquet claim is made.
