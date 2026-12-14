# MEDIMG-134–135: native low-dimensional state chart and conservative detached perturbations

The previously accepted native 0D/1D/3D probe (#60, run 49189948795,
artifact 16708771110) provides exact outer and model checkpoints.
This development independently replays that retained evidence. It
does not recompute the native source or its qualified continuation.

## 134: separate physical storage from algebraic and cached state

Parse the pinned Coupler/0D/1D checkpoint wire formats, including
nested quoted configuration identity, accepted time, native volume,
and saved histories. Bind the exact model payloads to the original
outer checkpoint and to the observed phase and accepted ledger.
The reviewed synthetic 0D model contains three storage volumes
(ventricle, arterial reservoir, venous reservoir), two prescribed
pressure nodes, four resistive branches, and ideal mitral/aortic
valves. Pressure, branch flow, and BE quadrature history are not
additional independently perturbable storage coordinates.

At fixed absolute time and prescribed port pressure, reconstruct
p = E(t)(V - V0), q = delta p / R on resistors, and
q = max(delta p,0)/R on the ideal valves. Retain the valve pressure
margin and active-set changes rather than smoothing the law.

For the one reviewed nonviscoelastic 1D vessel, use native FV cell
areas and flows. Recover volume as sum(A_i dx). Retain the actual
velocity/pressure/wave-speed and reconstruction caches, terminal
star states, time history and prior port work without fabricating
replacement cache values. The original native representation uses
mmHg/mL in 0D and SI in 1D; the independent chart is entirely SI.

## 135: joint low-dimensional inventory tangent

Keep the first and last 1D cell fields fixed. This is a conservative
restriction on adjacent cell values, not proof of unchanged native
terminal star state. The detached chart contains three storage
volumes, interior 1D areas and interior 1D flows. Use scales of
1e-10 m3, 1e-7 m2 and 1e-9 m3/s, respectively, then construct
an orthonormal right nullspace of the combined volume gradient
[1,1,1,dx,...,dx,0,...,0] times the coordinate scales.

Four illustrative directions use storage redistribution, area
redistribution, flow perturbation, and transfer of inventory
between the 0D and 1D domains. Both signs and both dimensionless
amplitudes (0.1, 0.05) must preserve combined volume to a roundoff
budget and keep area and storage positive. The combined inventory
transfer is a detached perturbation only; it does not preserve
the separate prior port ledgers or establish interface DAE
consistency. Pressure and flow for the 0D algebraic law are
recomputed at the same accepted time; no 1D cache reconstruction,
native checkpoint editing, 3D perturbation, or native propagation
is performed.

## Evidence and next steps

    python scripts/active_low_dimensional_state_audit.py prepare PRIOR CHART
    python scripts/active_low_dimensional_state_audit.py verify PRIOR CHART --expected-sha256 SHA256

The focused CI first runs manufactured checkpoint/valve/inventory
regressions, then downloads the previous real accepted evidence,
independently binds both retained source and unperturbed continuation,
and publishes a detached NPZ and manifest. The independent audit
recomputes operands and retains original bytes. The source artifact
has a finite retention period; recover exact bytes if unavailable.

Native 0D/1D restart injection and algebraic/cache reconstruction,
complete consistent DAE perturbation, and the native full-period
return operator (MEDIMG-136) remain open. Do not write the detached
candidates directly into a native checkpoint or interpret their
tangent dimension as a certified complete DAE state space.


## Follow-up: fixed-time ideal-valve directional audit

At fixed absolute time and fixed prescribed ports the pressure direction
is E(t) dV/ds. For each ideal valve q=max(delta p,0)/R, a baseline
strictly inside one active set has its corresponding linear tangent.
At delta p=0, the right derivative is max(d(delta p)/ds,0)/R and the
left derivative is min(d(delta p)/ds,0)/R. A nonzero directional slope
can also cross a switch away from the baseline; the report identifies
the exact crossing in dimensionless probe coordinates and compares
observed forward/backward secants to the finite hinge-law prediction.
A centered difference over a crossing is not a smooth local Jacobian.

The existing retained evidence format remains unchanged. An optional
separate JSON report is generated only after independently replaying
and verifying an explicitly anchored chart manifest:

    python scripts/active_low_dimensional_state_audit.py verify PRIOR CHART --expected-sha256 SHA256 --directional-output valve-directional-audit.json

The report binds the prior receipt and chart manifest, covers both
accepted stages, all four directions and both amplitudes, and records a
floating-point secant error budget. Manufactured tests exercise a
baseline kink, a switch crossed only by the full probe, and zero
storage direction. This is a detached fixed-time 0D algebraic diagnostic;
it is not a native restart, historical quadrature derivative, 1D cache
recovery, coupled return operator, or Floquet qualification.


## Cross-run retained chart verification

The native 1D fork workflow initially built successfully but stopped
at exact JSON report equality when replaying the previously verified
chart on another runner (run 49210447895). Basis diagnostics near zero
are representation-dependent. Recompute the orthonormality and
inventory-nullspace residual for *each* stored and freshly derived
basis, validate both against explicit invariant bounds and a
roundoff-scaled diagnostic budget, and compare the subspace projector.
All other report fields, source identities, physical operands, valve
decisions and candidate arrays still require exact replay. A remaining
mismatch reports the exact JSON path or operand name; no physical
acceptance tolerance is weakened. Passing the native CI is still
required to confirm that this resolves the original failure.
