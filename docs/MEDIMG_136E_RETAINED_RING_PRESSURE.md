# MEDIMG-136E-04E: source-bound retained frozen-ring pressure closure

This stage uses the pressure solver from 136E-04C/04D and consumes four
previously accepted artifacts without a new native build or propagation.

| Input | Workflow run |
| --- | --- |
| retained-low-dimensional-state-chart | 49204212704 |
| retained-joint-restart-candidates | 49223731879 |
| retained-interface-flow-diagnostics | 49228658047 |
| retained-native-instantaneous-ports | 49234890252 |

The chart and joint manifest hashes are externally pinned. The other
packages are fetched from the exact successful producer runs; their
manifest inventories and terminal receipts must match. Compare the
source generation, clock, chart manifest, native 1D fork-report SHA,
joint manifest, held commands, and each native fork checkpoint SHA.
Replay the low-dimensional evidence offline. The 3D cap integrals
and 3D inventory are reused from the previously reviewed #84/#87
artifacts, not claimed as new independent 3D field quadrature.

Test the accepted source and each of the eight frozen-3D joint candidates
at three prescribed symmetric pressure-change budgets (100, 1000,
5000 Pa). These are engineering sensitivity probes, not clinical or
native restart acceptance limits. Each case reports held residuals,
the perturbation-induced residual change from the accepted source,
each pressure bracket/result, per-junction residual budgets, and
candidate pressures only if all three roots pass. Do not adjust the
flow gate to make an arm pass.

An independent re-evaluation uses the 0D algebraic branch law with
the solved pressures, plus the 1D characteristic relation expressed
as the change in wave speed relative to the verified instantaneous
observation. A solver result failing the independent flow gate is
retained as a negative result, with no candidate pressure vector.
The accepted historical ledger is bound to the retained interface
receipt; no historical values are reconstructed or overwritten.

This is deliberately a frozen-3D approximation: changing port pressure
has not changed 3D velocity, pressure or traction, and there is no
3D pressure-to-flow response, momentum consistency, native history
recovery or coupled DAE qualification. Passing all three instantaneous
flow constraints is not a native restart. Negative results are not a
proof of infeasibility of the full coupled DAE. The next phase needs
the 3D pressure response and joint pressure/traction/momentum gates.

The dedicated workflow runs manufactured regression tests and the
retained replay; do not merge until the parent solver and this stage
pass their respective checks. Local full repository execution is
unavailable in this environment (GitHub DNS resolution fails).
