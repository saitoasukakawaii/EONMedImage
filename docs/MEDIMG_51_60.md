# MEDIMG-51–60 — native coupling closure and acceptance gates

Stacked on MEDIMG PR #10, with the opt-in native EONCardio1D pressure-balanced artery candidate bf0c7bb99e3207eb3f0b4db32e06dcc5afbf2c50. No changes to pending AI PRs #11/#12. The original native rest failure is retained in PR #10 and must be resolved before merge.

| Stage | This implementation | Remaining gate |
|---|---|---|
| 51 | Native topology/geometry checks retained; explicit variable thickness discretization diagnostics | Native coupled runtime |
| 52 | Reviewed piecewise-linear hLists on uniform native face grid, opt-in, error gate | Native upstream PR #3; spatial E and nonlinear constitutive calibration not implemented |
| 53 | RCR SI impedance, backward Euler update, native 0D and EONSim outlet fragments | Identification/calibration from measured pressures and flows not claimed |
| 54 | Independent per-window 1D outward / 0D inward volume, pressure, pressure-work and storage audit | Real 1D/3D interface integrals not produced by a native 3D adapter |
| 55 | Reviewed native profile representability gate for mapped nodal field, preserves discrete flux and rejects unrepresentable tangential/spatial components | Arbitrary nodal MRI native 3D loading still unsupported; do not pretend scalar waveform is a spatial profile |
| 56 | Actual native Cardio0DBridge closed passive 0D–1D driver and receipt | EONCardioCoupling common dynamic 3D adapter is not yet merged/qualified |
| 57 | Explicit dissection TL/FL component graph, parallel tears and isolated components preserved | Axial network, physiological tear impedance and 3D domain decomposition require reviewed data |
| 58 | Independent phase-aligned consecutive-cycle criterion and per-window conservation | Actual converged physiological cycle not claimed |
| 59 | Deterministic radius/thickness/modulus scenario recomputation with assumptions | No patient uncertainty distribution or joint solver propagation claimed |
| 60 | Hash-verified reviewed native case bundle with explicit nonoverlap and pressure datum | Actual patient segmentation, wall/tear review, measurement and full-cycle FSI needed |

The new coupled example is a tapered Y, constant E with explicitly nonuniform face thickness, closed passive source and return reservoirs and two live RCR beds. It uses the native BE bridge (not a second 1D/0D solver), 24 accepted nonzero macro windows. Raw per-port native 1D volume/work and independently derived 0D junction flow from the accepted branch states are recorded. Python checks each port, each window and storage (not just global cancellation). Fixed distal-pressure EONSim fragments are alternative inputs, not applied together with the live return reservoir. A static-pressure work audit is not full mechanical energy conservation.

Use `python scripts/native_coupled_fixture.py setup OUT` then the native C++ driver and `python scripts/native_coupled_fixture.py audit OUT`. All clinical and full 3D dynamic claims remain gated. Existing accepted CTA masks are not rerun as new work.

New CLI commands: `python -m eonmedimage.exchange coupled-prepare NATIVE SPEC OUT`, `coupled-check CASE`, `audit-windows HISTORY SPEC OUT`, `network-sensitivity NETWORK SPEC OUT`, `dissection-graph ANATOMY SPEC OUT`, `native-profile MESH MAPPED SPEC OUT`. Native-profile verifies the exact mesh checksum and patch indices, uses a prescribed geometric profile, compares the full vector field in lumped L2 and max nodal error, checks the existing native inlet preflight, and refuses swirl or other unrepresentable components above reviewed thresholds. An accepted approximation is not arbitrary native nodal ingestion.
