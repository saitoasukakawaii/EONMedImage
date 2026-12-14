# MEDIMG-136E-03 precursor: joint harmonic wall/velocity tangent

The prior volume-only geometry direction had no compatible finite
cap-integral and divergence arms in the retained synthetic case.
This step introduces a more restrictive first-order direction selection
before attempting the unchanged finite recovery.

For the accepted geometry and velocity, define the cell-divergence
and cap-integral velocity rows B(g), and retain the target B(g0)v0.
Let E be the reference harmonic extension from independent solid
history increments. The analytic geometry derivative J differentiates
B(g)v0 along E. For a Tet4 with velocity gradient G and displacement
gradient H, the divergence derivative is -tr(G H). For the fixed
Cartesian caps, the derivative of the oriented P1 flux follows from
the derivative of the signed yz triangle area. The volume gradient V
is independently assembled by the existing geometry chart.

The joint tangent satisfies B dv + J z = 0 and V z = 0. Scale geometry
and velocity unknowns separately by physical length and speed, then
normalize each combined row. Eliminate the numerical velocity range
with the thin SVD of its scaled block A: the necessary wall constraint
is (I - U_r U_r^T) G_scaled z = 0. Add the volume gradient and exclude
the two transverse translation directions. Project the previous wall
seed onto this restricted wall space. An ambiguous velocity rank is recorded as a fail-closed outcome. For
an ambiguous wall rank, the rank interval is retained and all modes in
the existing ambiguity band are additionally excluded from a conservative
trial subspace; no resolved wall rank or nullity is asserted. An empty
projection is not accepted as a usable direction. Independently
recheck the linear residual and report retained seed fraction.

The first-order result is only a screen. At both signs and both
previous amplitudes, attempt the existing harmonic finite-volume
correction followed by the existing strict cap/divergence recovery.
The finite volume correction may move the seed away from the joint
tangent; a finite target may remain incompatible. Reject a zero or
pure-translation fluid increment, but do not interpret this filter as
a proof that every accepted increment contains strain rather than
rotation. Keep all rejected arms as negative records. Only finite
arms that pass the original geometry, pressure, alias, divergence
and cap flux checks are published as detached operands.

The focused workflow reuses retained ALE evidence from run 49203992861,
with no repeat of native FSI propagation. Manufactured tests compare
the analytic geometry derivative against centered differences and
check the combined range/volume constraints and empty-tangent cases.
Passing CI is not a claim of successful finite recovery unless the
report contains compatible finite arms. No native checkpoint is
modified, and no pressure/momentum DAE, cross-domain history, periodic
return, or Floquet qualification is claimed.

This is the first-order and strict finite-screening precursor of
136E-03, not a nonlinear joint geometry/velocity solver. If finite
recovery remains impossible, a bounded nonlinear constrained
correction with independent physical validation is still required.


## Retained-case rank ambiguity

The original retained run 49226165016 passed the four manufactured
regressions, then stopped at the wall SVD rank gate. The conservative
screen keeps the original cutoff and decade-wide ambiguity band.
It eliminates every wall singular direction at or above the lower
edge of that band, not merely those above the nominal cutoff. It
publishes the rank interval, spectrum and conservative nullity separately.
An ambiguous velocity range is not eliminated. Both the full linear
residual and the original finite geometry/velocity gates remain
mandatory. New regression cases exercise ambiguous wall and velocity
ranks and an empty conservative trial subspace. A passed workflow
without positive finite arms is still negative physical evidence.
