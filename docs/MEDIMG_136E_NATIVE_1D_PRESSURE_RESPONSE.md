# MEDIMG-136E-04J: retained native 1D finite-window pressure response

The 1D source, accepted outer/generation hashes and 6.25 ms interval
are identical to #96 and #98. Global pressure indices are (0,1).
The nine held-pressure arms use the existing 1D adapter's CFL fraction
0.5 and maximum of 10000 substeps.

A revision-gated research-only overlay is applied to the previously
reviewed checkpoint implementation. It captures the actual adaptive
substep duration, time, reconstructed Hancock face operands, numerical
boundary star area/flow, native port samples, FV endpoint areas and
next CFL limit. It does not alter the numerical update or tolerances.
The overlay is restricted to the reviewed serial elastic single vessel
with two pressure-controlled ports. Each new arm uses disposable
clones, and accepted source bytes are checked after the trial. Final
native checkpoint restore and restoration to the original source must
be exact. A rejected native trial exposes no accepted endpoint.

The Python audit re-evaluates the elastic characteristic algebra from
the observed Hancock face inputs and immutable wall constants, checks
the actual inlet/outlet signs, integrates the outward flux and pressure
work, and checks each FV substep and full-window inventory. The signed
window mean is inward-positive. The terminal stars and FV area are
bound to the final native checkpoint. The native face parameters
must match the reviewed geometry/datum/density and remain invariant
across all arms. The independent audit does not reimplement the entire
MUSCL-Hancock predictor or establish a rigorous discretization-error
bound. It retains the prior 1D isolated-trial balance tolerance
(1e-18 m3 + 1e-10 relative) and applies explicit engineering comparison
scales for characteristic algebra and integrated volume.

The common paired-amplitude screen retains all negative/unresolved
arms, uses the previous 1e-12 absolute / 5% relative engineering
thresholds and publishes a matrix only if every entry and column
passes. A negative screen fails the CI qualification and retains
its evidence. No previously solved FSI/0D arm is rerun. No instantaneous
DAE Jacobian, coupled Newton convergence, restart or clinical claim
is made. The next stage must consume the independently reviewed
0D/1D/3D manifests and assemble a real three-domain Jacobian.
