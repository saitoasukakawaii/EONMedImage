# MEDIMG-136E-04B: native instantaneous elastic port observation

The retained 1D fork checkpoint preserves the previous accepted substep
MUSCL-Hancock predictors and terminal stars. Those cached quantities
are not current-time terminal fluxes. This bounded research observer
recomputes the native spatial reconstruction and pressure-controlled
characteristics with zero Hancock predictor duration, on a private
clone of the accepted state. It never calls solverEuler, trialWindow
or a time-advance routine on the original or clone.

The overlay targets EONCardio1D
7b446c23290821bd0c92e03e1230971c8901f780 after the exact reviewed
Coupling checkpoint patch at fb4419b0b3e56a053c5d061953e454108e3a92c3.
Only the reviewed committed single-vessel elastic arterial case with
two ordered pressure ports is supported. Reject viscoelasticity,
dynamic external pressure, venous walls, tree boundaries, tracked
compliance, pending trials, invalid pressure commands, nonpositive
reconstruction and non-subcritical characteristic states.

The probe checks byte-identical checkpoint restoration and preservation,
no pending trial, identical clock, deterministic repeat observations
and rejection of an invalid command. The native initialization logs
are saved separately from structured observations.

The independent Python audit reconstructs the two terminal spatial
fields from accepted FV values and the pinned Superbee/xi_R limiter,
including the pressure-balanced area transformation where configured.
Face geometry, stiffness and reference wave-speed operands are sampled
from the native code and required to remain unchanged across forks;
they are not independently rederived from arbitrary input geometry.
With positive inward/outward signs distinguished, independently check
the elastic pressure inverse, wave speed, outgoing invariant, pressure
tangent and subcritical conditions. The observer uses the accepted
outer junction pressures, not newly equilibrated coupled pressures.

The focused workflow consumes the low-dimensional chart (run
49204212704) and the already verified native 1D fork evidence (run
49217696907). It independently replays the chart, checks all retained
fork receipts and observes both accepted snapshots and all sixteen
previously qualified 1D forks. No native propagation or previously
validated trial is rerun. The output records new inward-flow changes,
native binary and checkpoint hashes, and a manifest.

This is a same-state spatial characteristic observation, not the
finite-duration MUSCL-Hancock numerical flux, a historical integrated
volume, a simultaneous 0D-1D-3D boundary-pressure equilibrium, a native
coupled DAE restart or Floquet qualification. Further development must
bind all domain ports at a common clock and solve the applicable coupled
constraints without manufacturing history. Qualification requires
actual passing CI; code submission alone is insufficient.
