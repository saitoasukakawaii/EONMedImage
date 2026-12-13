# MEDIMG-45–50: native 1D exchange and registered boundary handoff

Base a829f4a9bbd8de12240af323bba6982dccf60186. The native EONCardio1D source is now present at 2515d1f1d9487499c12ac8f14ae8bebbd9868ba6. The separate AI PR #9 is not modified. EONCardio0D and EONSim-new source remain unchanged.

| ID | New implementation |
|---|---|
| 45 | Verified neutral-to-native arterial configuration, topology and contiguous native node IDs |
| 46 | Uniform native xLists/RLists, exact piecewise-linear geometry integrals, discretization gates, h0/hR and pressure datum |
| 47 | 1D/3D explicit patch crosswalk with center/area/outward direction and same-domain versus adjacent-domain signs |
| 48 | Actual C++ EONCardio1D build and new tapered Y native transaction benchmark |
| 49 | Reviewed proper rigid MRI-to-mesh transform with vector rotation and flux-preserving mapping |
| 50 | Checksum-linked native bundle and independent exchange CLI; qualification receipts |

## Native preparation

Run from the existing EONMedImage environment:
```
python -m eonmedimage.exchange native1d-export neutral-dir native-spec.json native-dir
python -m eonmedimage.exchange native1d-check native-dir
```

Example native-spec.json:
```json
{"reviewed":true,"reference_pressure_pa":10000.0,"external_pressure_pa":0.0,
 "pressure_reference":"common_static_pressure_datum","period_s":0.8,
 "max_dx_m":0.001,"poisson_ratio":0.5,"cfl":0.5}
```

The actual native arterial reference area is at Pext+Pd. Image radii are treated as reference radii only after explicit review. Native h0 or hR must represent the supplied thickness exactly within numerical tolerance; arbitrary varying thickness and venous laws are not silently approximated. A uniform cell-center radius is the average of adjacent face radii. Compared with the exact piecewise-linear centerline radius integrals, default max reference volume error is 2%, viscous resistance quadrature error 3%; these are discretization gates, not pressure/flow accuracy guarantees. Native branches are all-external-terminal elastic arteries. Terminal loads and time commands remain external. No pressure value is inferred from medical geometry.

## Port relation

`python -m eonmedimage.exchange crosswalk native-dir verified-mesh-dir match.json port-map.json`

match.json: reviewed true, relation "same_anatomical_domain" or "adjacent_coupled_domain", position_tol_m, area_relative_tol, optional min_normal_cosine. Native node IDs are not physical patch tags. For same domain, outward flows have the same sign; adjacent domains require opposite outward normals and flow signs. Static pressure sign is unchanged under a common datum. Match one planar, edge-connected mesh patch per native port and reject ambiguous or disjoint cap geometry. This is a geometric audit, not a coupled 1D/3D time integration.

## Registered MRI

`registered-flow FLOW SPEC OUTPUT` requires reviewed true and source_to_target_lps_mm: 4x4 proper rigid transformation. Geometry in LPS/mm, velocity in m/s. The vector is rotated without translation, the origin is transformed, voxel spacing unchanged. Reject scaling, reflections, shear. `registered-boundary MESH FLOW SPEC OUTPUT` uses a registration object of the preceding form, tag, optional target_outward_m3_s and max_correction_m_s. This retains the existing P1 discrete flux gate; it is not arbitrary native nodal boundary ingestion by EONSim or measured registration accuracy.

## Verification

New native CI builds pinned EONCardio1D, not a surrogate. Uses a new tapered Y with nontrivial commanded flux windows and independently checks volume, each port's transferred volume, exact node/branch identity, rollback and positive area. All native qualification claims depend on actual CI receipts. Does not claim real patient full-cycle calculation, physiological parameter inference or coupled 0D/1D/3D convergence. Historical MEDIMG-35–44 full cycle run 49110596473 passed 32/32 steps on 3281 Tet4 with maximum residual 8.86e-12; do not rerun as new evidence. No patient data committed.

For a partial adjacent-domain interface with different physical tags, explicitly supply `pairs: [{"native_node":1,"mesh_tag":104}]`; unpaired ports remain visible in the receipt. Same-domain audit requires complete coverage. Real EONMesh cap geometry and rotated velocity flux are verified on a new 24-sector conforming tube fixture. Registered nodal NPZ embeds the source-flow checksum and the reviewed transform; standalone transformed flow writes a companion registration JSON.

## Native rest-state correction
The original pinned native build linked successfully but the tapered Y rest test rejected the state (run 49116578506, job 151088115052). The native arterial area reconstruction and local geometry derivative were not well balanced. The reviewed export now opts into the pressure-balanced elastic artery mode from EONCardio1D PR #3, exact commit bf0c7bb99e3207eb3f0b4db32e06dcc5afbf2c50. Legacy default remains unchanged. Native validation is pending; the rest and loaded conservation thresholds are unchanged. Do not merge this integration before the upstream PR and matching tests qualify.
