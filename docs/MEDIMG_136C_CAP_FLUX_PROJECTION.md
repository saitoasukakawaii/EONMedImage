# MEDIMG-136C precursor: detached integrated-cap-flux kinematics

The previous MEDIMG-133 recovery held each free cap-normal velocity
while preserving the accepted cellwise divergence. With a deformed
cap the integrated flux may nevertheless change. This complementary
research recovery instead imposes the two *individual* physical cap
fluxes, not only their net sum. It intentionally permits free nodal
normal velocities to change. The previous projection is unchanged.

For the reviewed fixed Cartesian caps and P1 physical velocity,
the outward flux row has signed current triangle area / 3 at
each vertex, assembled through the independent velocity aliases.
The owning fluid tetrahedron determines/checks the outward sign.
Write F0 and F1 for the accepted and current cap rows, A0 and A1
for the corresponding cell divergence operators, and v for the
accepted velocity. Solve a minimum consistent kinetic-metric
correction for delta satisfying

    A1 delta = (A0 - A1) v
    F1 delta = (F0 - F1) v

The matching fluid/solid velocity aliases, fixed solid components,
geometry, pressure and displacement history are unchanged. Row
normalization and SVD rank checks reject incompatible targets.
Direct independent triangle quadrature verifies both cap integrals.
The audit also reports whether the cap-integral targets are possible
without changing any free cap-normal velocity. That boolean is not
a proof of full simultaneous divergence compatibility.

Manufactured tests check winding independence, a zero update,
transverse stretch with a nonzero flux defect, and rejection of
changed input velocity. The dedicated CI retrieves the verified
MEDIMG-133 artifact (run 49203992861, artifact 16713209517), replays
the offline evidence and tries both signs and amplitudes. Incompatible
arms are retained as explicit negative records; a completed workflow
alone does not imply all arms are feasible. No native FSI case is
repeated. The detached results are hash-bound to the original
projection manifest and accepted source generation.

This is an instantaneous kinematic constraint, not an ALE swept-volume
or time-integrated coupling ledger, pressure/momentum recovery,
consistent native 3D DAE restart, periodic return map, or Floquet
qualification. Those gates remain open.
