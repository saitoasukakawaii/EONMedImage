# MEDIMG-136E-04I: retained native 0D finite-window pressure response

This stage acquires the 0D counterpart of the screened 3D response
(#95/#96). It does not repeat any previous native FSI run and does not
modify the accepted coupled checkpoint. The source is the first accepted
window of artifact run 49188002397, additionally bound to the exact outer
and native generation digests of the successful #96 screen.

The two local pressure indices are global (0,2). Each arm restores the
same immutable native 0D checkpoint and holds its two commanded pressures
for the original 6.25 ms window. Use the existing pinned adapter and BE
substep limit. No research overlay or change to native solver tolerances
is required. There are nine arms: base, plus/minus 0.01 Pa and plus/minus
0.005 Pa for each pressure coordinate. A disposable endpoint trace of
each new arm reconstructs the exact native macrostep partition and
must reproduce the macrostep checkpoint and integrated flux; both native
copies are rolled back exactly. Rejected native arms expose no state.

The independent audit decodes every native endpoint, reconstructs the
passive/cosine storage pressure and ideal-resistive valve branch laws,
checks every node's BE volume residual, and sums signed inward port
volumes. Proximal flow is negated; distal flow is not. The output is the
window-mean inward flux, not the final instantaneous port observation.
Valve margins are retained for diagnosis. The prior isolated 0D
comparison and storage budgets are retained (1e-18 m3 + 1e-9 relative
for integrated flow; 1e-16 m3 + 1e-10 times initial storage for balance).
The derivative comparison scale also propagates the per-endpoint
native/independent branch-law budget, 1e-15 m3/s + 1e-10 relative.
This is an engineering agreement scale, not a certified truncation
or nonlinear solver error bound.

Use the #96 two-amplitude screen at its existing engineering defaults,
1e-12 m3/(s Pa) absolute and 5 percent relative. Negative screens keep
the raw evidence and fail the qualification job; they do not release a
usable matrix. The immutable manifest binds commands, logs, checkpoints,
receipts, and the screen record. The record follows the existing
three-domain assembly interface. Native 1D acquisition is still
required. No instantaneous DAE Jacobian, smooth valve derivative,
multiwindow coupling convergence, restart, or clinical claim is made.
