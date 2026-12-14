# MEDIMG-136E-04F: native finite-window 3D pressure response

The preceding frozen-ring pressure solve uses a fixed 3D cap flux.
This stage measures the missing two-port response on the native FSI
adapter at a positive, fixed backward-Euler time interval. It is
not the instantaneous DAE pressure tangent.

## Source and experiment

Reuse the accepted first-window artifact from run 49188002397.
Independently replay its source receipt and chart, copy exactly its
immutable accepted generation, and restore the 3D adapter payload
from the original complete outer checkpoint. The same held pressures,
mesh, boundary conditions, time grid, checkpoint signature and
native PETSc 3.23.7 ABI are retained.

Only the 3D domain is advanced. Each new trial is an independent
clone from this same source. There are nine arms: a held-pressure
reference and both signs of 0.01 Pa and 0.005 Pa on each cap.
These are chosen engineering probe amplitudes for the reviewed
synthetic fixture, not clinical pressure thresholds.
No original coupled trajectory or previously accepted first window
is rerun. A rejected trial cannot publish an accepted generation.

For each accepted arm, independently read the new HDF5 checkpoint
and reconstruct physical current cap area, outward P1 cap flux
and fluid Tet4 inventory. Check the native inward volume and
outward work against the BE endpoint, and retain the previous
storage gate 1e-11 m3 + 0.03 times the sum of absolute port volumes.
Verify that source files, source generation bytes, and original
adapter descriptor remain unchanged.

## Observables

Rows of the response matrix are inward-positive cap 1 and cap 2
flow; columns are their respective commanded pressure increments.

    J_h[:, j] = (Q_in(p + e_j*eps) - Q_in(p - e_j*eps)) / (2*eps)

Compute the full and half-amplitude matrices separately in
m3/(s Pa), and h times those matrices in m3/Pa. Preserve
the absolute and relative column disagreements and even residuals.
No symmetry, diagonal dominance, positive-definiteness or
sign is imposed on the measured native response.
A missing/rejected arm prevents publication of the complete matrix.
A zero-response column does not prove derivative accuracy.

## Validation and limits

The isolated Python response module passed eight manufactured
regressions locally on byte-identical source and test Git blobs.
The dedicated native build and retained checkpoint replay still
require CI. The full local Git checkout is unavailable due to DNS
resolution failure. No actual native pressure response is claimed
until the artifact exists and is independently inspected.

This measures the discrete positive-duration BE map, not a
same-time equilibrium pressure correction. Do not insert it
into the instantaneous frozen-ring solver as though both time
levels matched. A subsequent finite-window coupled pressure
response solve can use matching 0D/1D time integration, while
the native DAE consistency problem still requires appropriate
instantaneous momentum, constraint and history treatment.
