# MEDIMG-136E-04K independent archive review

This is a separate read-only verifier, not a replacement for the primary
04K–04N pipeline in PR #100. It does not import the production exchange
module and performs zero native solves. It checks the exact original
archive and producer manifest SHA-256 values before reading raw states.

## Reproduction

Install NumPy and h5py, then run:

    python scripts/verify_retained_ring_archives.py prior.zip zero.zip one.zip three.zip

The exact GitHub Actions artifacts are:

| Role | Run ID | Artifact ID |
| --- | --- | --- |
| Original accepted window | 49188002397 | 16706908064 |
| 0D response | 49270415565 | 16742057492 |
| 1D response | 49271867569 | 16743237707 |
| 3D response | 49241448088 | 16732502745 |

The verifier checks the nine arms per domain, reconstructs 0D BE branch
fluxes and per-node volume balance; reconstructs 1D elastic characteristic
fluxes and FV volume balance from the native traced face operands; and
integrates 3D cap flux and fluid volume from Gmsh and HDF5. It recomputes
full and half derivatives by quadratic interpolation on the actual
representable pressure commands, rather than calling the production
paired-screen function. The result includes the assembled Jacobian,
residual and first linearized direction.

## Independently observed local result

All four ZIP hashes and 208 producer-manifest entries verified. All 27
native trials were accepted in the retained receipts. Local regression:
7 tests passed. Maximum absolute differences between independently
reconstructed mean flux and producer observations:

- 0D: 1.6543612251060553e-24 m3/s
- 1D: 2.6469779601696886e-23 m3/s
- 3D: 0 m3/s

The largest independently observed storage residuals are 2.3284e-21,
5.3856e-21 and 2.9153e-16 m3 respectively. The assembled matrix condition
number is 3.774803150776175. Its first linearized pressure candidate is
(0.03607135097637809, 0.10389546890840068, 0.07972279303268882) Pa.

Scope is the pinned synthetic fixture only. The tool corroborates the
producer finite-window derivatives; it does not recreate the native 1D
predictor, the full uncertainty propagation of the primary screen, or
native nonlinear convergence. A linearized candidate is not an accepted
coupled checkpoint. 04L–04N still require their actual native results.
No clinical, portable restart, or instantaneous DAE qualification.
