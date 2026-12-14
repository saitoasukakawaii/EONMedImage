# MEDIMG-136E-03B: bounded nonlinear joint kinematic projection

This detached research precursor extends the first-order joint tangent of
136E-03. Its PR is stacked on the tangent branch while that implementation
awaits acceptance. It does not change the native checkpoint or the original
projection tolerances.

For current geometry g(z)=g0+E z and velocity v, the nonlinear residual
contains B(g)v-B(g0)v0 and V(g)-V(g0), where B includes every cell divergence
and both physical cap integrals. E is the reference harmonic wall extension.
The analytic Jacobian uses the existing fixed-velocity geometry derivative
evaluated at each current trial velocity; the velocity block is B(g).
Additional rows keep the two excluded transverse translation coordinates
at their predictor value.

Scale the wall and velocity unknowns separately, then fix the residual
scales at the source. A damped SVD least-squares Newton step is only a
search direction. It does not assert the rank of the full nonlinear system
or replace a constraint by an approximate fit. Backtracking must reduce the
entire scaled residual and keep the wall within 25% of the original signed
amplitude and the velocity increment within a bounded neighborhood. Trial
geometry must remain noninverted. Stop on failed progress or after a
bounded number of iterations.

The final acceptance is deliberately separate from the search:
- fluid inventory remains within the existing relative 5e-13 tolerance;
- the harmonic geometry increment, fixed components, matching traces and
  nonzero centered fluid geometry change are checked;
- recompute the final velocity using the existing strict mass-metric
  divergence/cap-integral recovery on the final geometry, not the
  nonlinear trial velocity;
- preserve pressure and all geometry in that final velocity recovery;
- reject excessive final velocity increments.

The focused CI reuses the retained ALE source from run 49203992861.
Manufactured tests check redundant/inconsistent Newton rows, a bounded
nonlinear volume correction on both signs, strict final flux/divergence
recovery, and rejection of excessive velocity or translation predictors.
The retained audit tries both signs and both previous amplitudes, saves the
merit/step history, and publishes operands only for fully accepted finite
candidates. No qualified tangent is an explicit negative outcome. A passed
CI with zero compatible arms is not a physical feasibility certificate.

The method is a bounded local search, not a guaranteed global nonlinear
constraint solver. It may still reject every retained arm. It neither
equilibrates coupled pressure and momentum nor reconstructs time history.
It makes no native DAE restart, periodic orbit, Floquet or clinical claim.
