# MEDIMG-136E-04C precursor: frozen-state interface residual and partial Jacobian

The reviewed ring uses three common junction pressure coordinates:
0D-to-1D, 1D-to-3D, and 3D-to-0D, in this order. All domain-port
flows use the positive-inward convention. The two 0D terminal
flows are (p0 - p_arterial)/R_prox and (p2 - p_venous)/R_dist.
The two 3D outward cap integrals are negated. The 1D pressure-
controlled characteristic uses freshly reconstructed interior
area and axial flow, not a previous Hancock predictor or star.

For an elastic arterial face set u_i to the outward interior
velocity, c_i to its wave speed, and w = u_i + 4 c_i.
At fixed outgoing characteristic:

    r = 1 + (p - p_offset)/beta
    A = A_ref r^2
    c = sqrt(beta r/(2 rho))
    u = w - 4 c
    Q_in = -A u
    d Q_in/dp = A(c-u)/(rho c^2)

The positive wall-law branch and subcritical condition are
mandatory. In particular w/5 < c < w/3, giving an open admissible
pressure interval. Reject its endpoints and any nonfinite operands;
do not clip pressure or change the characteristic invariant.

The residual is the signed inward-flow sum at each junction.
Its partial pressure Jacobian is diagonal for the frozen-state
model, with diagonal entries 1/R_prox + dQ_1,in/dp,
dQ_1,out-inward/dp, and 1/R_dist. The storage Jacobian has
entries -1/(R_prox C_arterial) and -1/(R_dist C_venous) at the
corresponding terminal rows. The cap-flow Jacobian has -1 in
the inlet and outlet columns of the relevant 3D junctions.

Manufactured regression tests cover both characteristic orientations,
open pressure intervals, all eight partial Jacobian columns,
zero residual, invalid data, and agreement with native-observer
flow and pressure-tangent operands. The raw observer adapter
checks identity and these quantities but is not a replacement for
the complete native spatial-reconstruction audit in 04B.

The frozen 3D pressure response is not a measured zero derivative.
The 1D interior is also held fixed. The three partial Jacobian
blocks must not be called the coupled 0D-1D-3D Jacobian. No root
is solved, no 3D pressure or momentum is equilibrated, and no time
or historical ledger is advanced. The next integration requires
the accepted 04B observation artifact and verified common source
generation, plus a separately reviewed native 3D response before
a full coupled pressure-equilibrium or DAE restart claim.
