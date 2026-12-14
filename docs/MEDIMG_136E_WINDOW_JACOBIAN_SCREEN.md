# MEDIMG-136E-04G/04H: finite-window pressure Jacobian screening and assembly

This stage provides an engineering sensitivity screen and a three-domain
assembly operator for the reviewed synthetic ring. It does not assert
native instantaneous DAE consistency. It has no dependency on unmerged
producer source files; its retained replay consumes the producer artifact.

## Elementwise screen

For each cap pressure, use the positive and negative full (0.01 Pa)
and half (0.005 Pa) commands from the native pressure producer. Compute
three-point derivative estimates with the actual representable pressure
increments, not an assumed symmetric denominator. All flow samples
are inward-positive finite-window mean flows in SI units.

The native/independent cap comparison budget is the existing
1e-14 m3/s + 1e-9 times the larger absolute flow. Propagate this
comparison scale through the difference weights, together with a
floating-point allowance. This is an engineering comparison scale,
not a rigorous bound on the native nonlinear solver or discretization
error. Require separately for every matrix entry:

    |J_full - J_half| + E_full + E_half
        <= atol + rtol * max(|J_full|, |J_half|)

Both pressure columns must also contain a response above the comparison
scale. Rejected or unresolved arms do not yield a usable screened
matrix. The selected half-amplitude matrix is not an extrapolation or
a certified derivative. One-sided differences remain in the report.
No previously approved physical conservation tolerance is changed.
The optional dispatch defaults (1e-12 m3/(s Pa), 5%) are explicitly
engineering sensitivity-screen settings, not clinical thresholds.

## Source-bound replay

The manual CI accepts an exact successful native pressure producer
run ID, producer commit SHA and independently recorded manifest digest.
It reuses the original first-window artifact (49188002397) and checks
the source generation, source inventory, time, held pressure commands,
raw arm receipts and retained endpoint file hashes. The input artifacts
are read-only. A negative screen is a legitimate recorded outcome.

## Three-domain assembly

Let the global pressure order be (0D-to-1D, 1D-to-3D, 3D-to-0D).
The local pressure indices for each domain are 0D=(0,2), 1D=(0,1)
and 3D=(1,2). If S_d selects local pressure coordinates, assemble

    R_Q = sum_d S_d^T Q_d
    J_Q = sum_d S_d^T J_d S_d
    R_V = h R_Q, J_V = h J_Q

All three domain records must be screened window-mean response records
with the same immutable outer/source-generation SHA-256, clock, window
duration, held pressure commands and inward-positive flow orientation.
Do not substitute instantaneous elastic port laws or historical stars.
Retain the full cross terms and report singular values and condition
number; no nonsingularity or convergence claim follows merely from
assembly.

The 17 isolated manufactured tests passed on matching source/test
Git blobs. Full repository CI and actual retained replay are pending.
The native 3D producer must first complete successfully. Matched native
0D and 1D pressure response records are still required before a real
joint Jacobian can be assembled. No new native simulations or changes
to accepted checkpoints are made by this stage.
