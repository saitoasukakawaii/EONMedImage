# MEDIMG-119–120: periodic restart seed and bounded matrix-free Krylov diagnostics

## 119: retain exact periodic reference, not a reconstructed replacement

The previously qualified circumferential case passed its periodic gate,
but its historical artifact lacks the complete exact restart chain.
A new periodic stability experiment requires a retained accepted source;
do not silently rerun that reference merely to populate evidence.

Given a source-complete archive produced by MEDIMG-97–100 and its
original live MEDIMG-85–90 journal, seal the actual committed state:

    python scripts/active_periodic_seed.py seal ARCHIVE LIVE_WORK SEED
    python scripts/active_periodic_seed.py verify SEED --expected-sha256 SEED_SHA256

The sealer independently replays the previous full-state and torsion
gates, verifies the committed segment receipt chain, reconstructs the
assembled ledger and phase files from the original segments, and binds
the final HDF5 native fields to the last accepted phase using exact
partition node IDs and coordinates. It checks the outer checkpoint
clock, ordered junction topology, pressures, native generation and
physics-signature identity. 0D/1D payloads are preserved byte for byte;
their model-specific internals still require native restore validation.
Only committed generation bytes, the exact partition and journal
records, and source archive enter the bounded immutable package.
Rejected trials and mutable current pointers are not copied.
The original live journal is locked while sealing. The manifest is
self-consistency evidence, not an authenticity certificate unless its
hash is independently retained.

A seed can be preserved even if the original horizon is exhausted.
Stage a new native scratch workspace only when a full additional
period fits within the original reviewed horizon:

    python scripts/active_periodic_seed.py stage SEED PROBE --expected-sha256 SEED_SHA256

The staged workspace contains the same partition and final accepted
native generation, and PROBE/checkpoint.txt is the untouched outer
checkpoint. The input fixture remains SEED/archive/inputs. No solver
is launched, no old accepted state is modified and no new periodic
result is claimed.

## 120: solver-independent matrix-free Arnoldi

The new return_map_krylov module implements real matrix-free Arnoldi
with twice modified Gram-Schmidt, a bounded basis and action budget.
It accepts an action on a fixed, dimensionless state space. Numerical
Ritz pairs are recomputed with fresh actions; complex Ritz vectors
are separated into real and imaginary directions. Unchecked pairs,
breakdown, incomplete Krylov span and finite-difference disagreement
are retained explicitly. A paired action helper supports two centered
perturbation amplitudes, unit-aware scaling and even-defect diagnostics.

The action callback must supply a consistent derivative of a fixed map.
The centered_action utility is solver-independent: it is not a native
checkpoint editor and cannot make arbitrary DAE perturbations admissible.
No full dense matrix is formed; only the small Krylov projection is
diagonalized. A fresh residual is a diagnostic of the supplied numerical
action, not proof that the return map is differentiable or that all
unobserved Floquet modes are stable.

The tests use manufactured nonnormal and complex spectra, nonlinear
amplitude dependence, zero maps, breakdown and explicit budget limits,
as well as exact synthetic HDF5/outer descriptor bindings and snapshot
tamper tests. The native PR #60 remains an independent prerequisite.
This PR does not claim full-period native propagation, arbitrary
complete-state native perturbation, actual Floquet multipliers, or
global native stability. These require source-complete periodic evidence
and verified multi-direction native action receipts.
