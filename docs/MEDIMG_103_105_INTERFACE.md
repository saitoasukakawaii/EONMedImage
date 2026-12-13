# MEDIMG-103–105: independent interface observations and reference directional action

## Source and scope

The merged MEDIMG-91–96 circumferential-support experiment passed its native
periodic gate; it is not proof that the original unsupported model's
instability mechanism has been established. MEDIMG-101–102 reference solid
modal analysis is merged in PR #39. Do not repeat those native solves just
to exercise the new observer.

This module consumes an existing source-complete archive from MEDIMG-97–100:

    python scripts/active_interface_observer.py active-offline --expected-manifest-sha256 TRUSTED_SHA256

The previous offline raw-data replay is run first. The new observer requires
the exact verified fluid/solid Tet4 meshes, the phase records and reviewed
configuration, independently checks matching interface face connectivity,
checks that every interface triangle has exactly one adjacent fluid cell,
and rechecks the archive bytes at the end. No native solve, MPI, PETSc, or
scheduler invocation is performed. Historical artifacts without the exact
source mesh bytes cannot satisfy the archive gate.

## 103 — physical traction diagnostic (not native residual conservation)

For each accepted phase endpoint, reconstruct current fluid coordinates
x = X + d_mesh. With P1 nodal velocity and pressure, the velocity gradient
is constant in each current Tet4, while pressure varies linearly. Use
sigma = -p I + mu (grad u + grad u^T). The face area vector points out of
the fluid, so the force of the fluid on the solid is -sigma n.

Integrate the traction against the Tri3 shape functions with the consistent
area-weighted mass matrix. This gives exact P1 face force, moment about
the declared reference axis center and trace power for the reconstructed
stress. This is a continuum stress reconstruction, not the stabilized
finite-element weak residual, numerical interface traction, solid reaction,
or evidence that the native discrete torques balance. The latter require
native residual operands on both sides and their explicit sign conventions.

## 104 — matching ALE kinematics

Check the common reference coordinates and compare endpoint d_mesh to
d_solid and fluid velocity to solid velocity at each matching interface
node. Preserve both displacement and velocity jumps; independently fit
small rigid rotations on the same interface points to avoid comparing
different node sets. Record the minimum determinant ratio for both domains
and reject inverted/degenerate cells. This is endpoint observation; it
does not establish a time-integrated ALE GCL or stage-level consistency.

The pinned EONSim revision 04eaf9c7 stores physical components 0–2 as
velocity, 3 as pressure, 4–6 as mesh displacement, 7–9 as structural
velocity, and stores solid displacement in its own checkpoint field.
This layout was checked against include/eonsim/discretization.hpp,
src/physics/fsi/state.cpp, and the native PhaseWriter.

## 105 — analytic directional derivative (reference precursor)

Differentiate D grad(u)^T = U, where D contains the current coordinate
differences and U the velocity differences:
d grad(u)^T = D^-1 (dU - dD grad(u)^T).
Differentiate the signed face area vector, Cauchy stress, lever arm and
nodal trace power. The derivative handles independent dx, du and dp.
Manufactured tests compare to a central finite difference on a skew cell.
For the archived phase observer apply an objective infinitesimal rotation
of coordinates and velocity about the declared axis and verify the
expected force/moment covariance residuals; power and area are invariant
under this rigid transformation. This is not a perturbation of the
native constrained/reduced unknown vector and is not a full coupled Jv.

## Next native closure

The pinned native source already exposes interface force replay and
power operands in src/physics/fsi.cpp and src/physics/fsi/power_audit.hpp,
and a projected-action verification path. For discrete angular momentum
closure and a true coupled tangent test, export the accepted reduced
state, exact configuration, reference/endpoint geometry, global DOF
ownership, admissible rotation direction, element residual operands and
native assembled/matrix-free action with the same state and time stage.
Then independently reconstruct the work/torque sums and central finite
difference with identical constraints. Do not equate the present Cauchy
traction diagnostic with those discrete residuals. Time and mesh
convergence (107–108), complete energy/angular momentum closure (109)
and coupled qualification (110) remain open.

The regression tests use manufactured tetrahedra and prescribed fields.
No new patient data, native computation or real archive result is claimed.
