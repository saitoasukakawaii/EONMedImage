# MEDIMG-121–124: native transverse velocity subspace and held-out linearity

PR #60 passed real single-window continuation and independent HDF5
verification (run 49189948795, artifact 16708771110). Its two-amplitude
relative directional discrepancy was 4.003143189891581e-10; the source
checkpoint remained unchanged. These are transient observations, not
a periodic reference. Reuse its exact zero-impulse and axial responses.

## 121–122: three affine velocity modes

A pinned incremental Coupling overlay extends the immutable BE fork
from rigid rotation to a trace-free transverse affine increment in the
current coordinates:
    delta v = (0, e*y + (s-r)*z, (s+r)*y - e*z).
The coefficients r,e,s represent axial rotation, transverse stretch
and transverse shear rates in 1/s. The velocity increment is affine
and divergence-free in current Tet4 fluid cells, and its axial
component vanishes on the fixed-normal caps. The native shared
velocity aliases, pressure, geometry, solid displacement, clock,
and other domain states remain unchanged. This is a bounded
single-rank kinematic impulse, not general DAE state consistency.

The isolated driver performs four new signed arms per named stretch,
shear and mixed direction (r=e=s=1, scaled by amplitude).
Amplitudes are +/-0.002 and +/-0.001 per second. No new unperturbed
or rotation arm is computed. All new arms extend the same retained
accepted source from phase 1 to phase 2 on the original fixed grid.
The old source/rotation/base evidence is independently replayed before
staging. No previous qualified full-cycle case is repeated.

## 123–124: independent multidirection response

Reconstruct each expected impulse using the original exact joined
geometry, accepted HDF5 fields and previously verified physical trial
map. Check matching aliases, preserved nonvelocity state and other
model checkpoint bytes, unique branch generations, final HDF5/phase
binding, complete fixed-grid ledgers and source immutability.

Using actual signed independent reduced velocity increments, form
three input columns X and observed endpoint directional columns Y.
Keep both central-difference amplitudes. Check rank(X), QR
orthogonality, and the held-out mixed response against the sum of
three independent directions. In explicit metrics (1e-5 m/s velocity
scale and the existing observed-channel floors), use QR X=QR and
singular values of Y R^-1 to report restricted input-to-observable
gains. The output contains redundant physical observables, so these
singular values depend on the chosen metric and are not eigenvalues,
physical energy gains, or Floquet multipliers.

The dedicated CI downloads the previous artifact, builds the new
pinned mode driver, and runs only twelve NEW one-window propagations.
Manufactured regression tests check affine divergence, velocity
aliases, rank deficiency, exact and intentionally inconsistent
mixed response, and restricted singular values. Native results and
compilation must pass CI before acceptance. Generalized MPI forks,
full independent DAE state perturbations, complete periodic seed
availability, full-period action and native Arnoldi remain open.
