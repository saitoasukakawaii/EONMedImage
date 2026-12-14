# MEDIMG-115–118: immutable native velocity impulse and paired response precursor

PR #49's native one-window Jacobian and independent discrete audit passed:
run 49188002397, artifact 16706908064, merged ba438edb9b2964b6fa51efa5533756f6e90b5a70.
The accepted 0.00625 s window is a transient source, not a periodic orbit.

## Native fork (115–116)
The new pinned EONCardioCoupling overlay adds an explicit research-only
clone/replacement operation and single-rank conforming BE native velocity
fork. It uses the native checkpoint reader and writer and recreates the
reduced alias layout, not a direct HDF5 edit. For the reviewed x-axis full
caps, the increment is omega*(0,-z,y), evaluated at current physical
coordinates. The fluid increment is affine, divergence-free and has zero
axial cap velocity; shared interface velocities use the same reduced row.
Prescribed velocities, geometry, pressure, solid displacement, physical
signature, BE clock and old integrated exchange records stay unchanged.
Other two domain model checkpoints and junction pressures stay unchanged.
This is an instantaneous admissible kinematic velocity impulse, not an
equilibrium solve or proof of consistency of arbitrary DAE perturbations.
Only one rank, matching interface and explicit bounded amplitudes are
supported. No overwrite of the original generation.

## Propagation and independent audit (117–118)
The new dedicated CI downloads the already-qualified artifact and
independently replays the source raw action/ledger, checks its hashes,
then copies only its accepted generation to a separate workspace. It
reuses the original outer checkpoint at phase 1; it does not recompute
phase 1. Five arms continue one NEW accepted phase: no impulse, +/-0.002
rad/s, +/-0.001 rad/s. The native probe requires the exact fixed clock
and no adaptive retry. It publishes model checkpoints, raw endpoint
observations, ledger and original/initial/final generation identities.
The independent Python verifier reads actual HDF5 bytes, independently
reconstructs the impulse using the source joined mesh and previously
verified trial map, checks unchanged fields and source hashes, binds
endpoint observations to native fields and checks conservation ledgers.
It reports the two centered directional differences on observed state
channels, omitting integrated mean flows, and their amplitude
disagreement/even defects with the existing unit-aware channel floors.
No new derivative acceptance tolerance is invented.

The driver also accepts an explicitly requested one-period continuation
from a verified beat-boundary checkpoint with sufficient remaining
horizon; the current evidence audit/CI intentionally certifies only
the retained first-window continuation. The native build and numerical
results must actually pass CI before claiming successful native forks.
The prior artifact has a finite retention lifetime; if expired, recover
the exact retained bytes rather than rerun the original case by default.

## Unmet MEDIMG-119–120
A true monodromy operator requires an accepted periodic reference
generation, complete state and admissible independent perturbations,
multiple directions, FD error bounds, and matrix-free Arnoldi with
residual-qualified eigenpairs. A single axial direction or one-window
response cannot determine Floquet stability. No full-cycle perturbation,
MPI qualification, or patient-specific claim is supplied here.
