# MEDIMG-136B precursor: isolated native 0D conservative storage forks

The retained chart from PR #78 (run 49204212704, artifact 16714268183)
contains source and continued snapshots, not a certified periodic orbit.
A clean revision-gated research overlay targets Cardio0D
01d285332ca03dda19558f3aeb7b230e3ce13f57 and CardioCoupling
fb4419b0b3e56a053c5d061953e454108e3a92c3. It adds a bounded native API
for the reviewed two-pressure-port, three-storage BE ring.

At fixed accepted time and prescribed port pressures, the native
elastance and resistive/ideal-valve elimination recover instantaneous
pressure and flow from separately conservative storage volumes.
The prior quadrature history, initial inventory, external inventory,
clock, and source bytes stay unchanged. Historical flow integrals
are not fabricated. The method rejects dynamic, viscoelastic,
inertial, nonlinear, and unsupported topology states.

The focused CI independently replays the previously retained chart
and exercises eight new isolated storage forks (two snapshots, two
amplitudes and both signs). Each checks invalid size, nonpositive
storage, nonconservative storage, nonfinite input, exact native
checkpoint roundtrips, and a short held-pressure BE continuation on a
disposable copy. The Python audit checks SI algebraic laws, all three
local storage balances, both inward port integrals, global volume,
and immutable retained bytes. The old 3D FSI case is not rerun.
Qualification requires an actual passing CI run.

This is only the 0D side of MEDIMG-136B: the native 1D and 0D forks
remain independent. No cross-domain inventory transfer, coupled
pressure/history consistency, 3D DAE restart, periodic return operator,
clinical validation or Floquet claim is made.
