# MEDIMG-136E-04A: time-level-aware interface flow diagnostics

This offline precursor consumes the pinned MEDIMG-136D joint evidence
(run 49223731879, manifest SHA-256
`43709ffdca413318f41e340ddaa5dc9ecb5ca81fa60423f726d1cc99c4a2fa6e`).
It handles only the eight accepted frozen-3D detached source candidates.
No native coupled checkpoint is written.

All fluxes use positive inward orientation. For the reviewed ring the
0D terminal branch flows map to (-Q0,+Q1), the 1D endpoint-oriented cell
and star values map to (+Qleft,-Qright), and the independently integrated
3D spatial cap flows are negated from the outward convention.

At a junction with two actual instantaneous observables (3D-to-0D),
report the signed inward sum. At junctions involving 1D, the current
cell values and historical accepted-substep star values are deliberately
separate proxies. Neither is a freshly solved instantaneous terminal
flux. Their mixed-time sums cannot certify interface closure. The
candidate's 0D branch law is reconstructed with its storage and the
source held port pressures; compare it to the same reconstructed law at
the accepted source to separate perturbation-induced change from
source reconstruction discrepancy.

The original accepted ledger is replayed at its existing tolerances.
Integrate its inward volumes and report window means separately from
endpoint diagnostics. No candidate integral is manufactured by
multiplying an endpoint flow by the historical window duration.

The focused workflow verifies the common source generation and pinned
joint manifest, rechecks positive separate-domain inventories and fixed
terminal adjacent fields, and checks all eight detached candidates. It
does not solve coupled pressures, reconstruct instantaneous 1D
characteristics, advance time or modify history. An observed nonzero
endpoint diagnostic is not itself a failure of the accepted integrated
ledger. This precursor must not be interpreted as a native DAE restart
qualification or a complete interface consistency solver.
