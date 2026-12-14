# MEDIMG-136E-04C/04D precursor: frozen-3D instantaneous pressure closure

This is a detached scalar pressure solve for the reviewed synthetic
0D–1D–3D ring, not a native coupled restart. The 0D storage pressures,
1D interior FV fields and 3D spatial cap integrals remain frozen.
All flows and pressures use SI units.

## Equations

Let `p[0:3]` be the junction pressures in the order 0D-to-1D,
1D-to-3D, 3D-to-0D. A cap flux is outward-positive. At each elastic
1D endpoint, a verified same-time observation fixes the outward
characteristic `I = u + 4*c`. The area and wave speed follow

    r = 1 + (p - p_external - p_diastolic)/beta
    A = A0*r*r
    c = sqrt(beta*r/(2*rho))
    Q_in(p) = -A*(I - 4*c)

The admissible branch requires positive radius and `I/5 < c < I/3`
(subcritical flow). Its inward flux derivative is
`A*(c-u)/(rho*c*c) > 0`. No historical accepted-substep star is
substituted for an instantaneous observation.

The three positive-inward sums are

    (p[0]-p_art)/R_prox + Q_in_left(p[0])
    Q_in_right(p[1]) - Q_cap_left_out
    -Q_cap_right_out + (p[2]-p_ven)/R_dist

With frozen state they are independent monotone scalar equations.
The caller supplies an explicit maximum pressure change in Pa.
Bisection is restricted to that trust interval and the interior of
the subcritical characteristic branch. An unbracketed or unresolved
junction is retained as a negative result; no partial candidate
pressure vector is released.

## Verification and limitations

The new research-only instantaneous flow residual budget is
`1e-13 m3/s + 1e-10 * max(abs(q_a), abs(q_b))`, applied separately
at each junction. This is not the accepted integrated volume ledger
and does not change any historical tolerances. The API checks all
three final residuals and the pressure-change budget.

The standalone manufactured tests cover known junction roots,
unbracketed roots, exact source closure, subcritical monotonicity,
invalid pressure budgets and a corrupted observation flow sign.
The native observer in PR #89 is a separate prerequisite for
retained evidence qualification. No retained candidate is reported
as qualified by these manufactured tests. A later source-bound
adapter must tie each observation to the same chart, source
generation, time, held pressures and native fork hash before
attempting the retained cases.

The frozen cap flow approximation does not enforce 3D traction,
momentum, pressure response, interface work or time-history
consistency. No time advance or checkpoint modification is
performed; even successful instantaneous flow closure must not
be interpreted as native coupled DAE qualification.
