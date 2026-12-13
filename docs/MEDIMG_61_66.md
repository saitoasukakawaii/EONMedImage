# MEDIMG-61–66: fixed 3D port qualification and coupled evidence

Stacked on MEDIMG #13. The current EONCardioCoupling ordered FSI adapter candidate (PR #3, 257f2ca36665e2135e3ee409b134e408e98631ec) requires completely fixed pressure faces without any fluid-solid interface nodes, native elastic BE, no additional inlet or embedded RCR. Most vascular mesh endcaps share their rim with the wall, so ordinary prepared FSI cases are not directly admissible.

## Boundary-model contract
Strict mode rejects shared cap nodes. The alternative **reviewed_clamped_annulus** mode explicitly replaces the rim triangles touching the shared interface with a stationary zero-fluid-velocity annulus. The entire original cap remains fixed in mesh displacement. The original solid rim must already be clamped. Pressure is applied only to remaining connected core triangles; all cores are checked for retained area, independent identity, and free normal flux DOFs. The original cap area and new pressure area, centroid, normal, and free P1 area weight are recorded. This is a changed boundary condition, **not physically equivalent** to the original open cap and not a substitute for a reviewed rigid cuff. Do not automatically apply to a patient geometry. No points, tetrahedra, triangles, solid mesh or interface labels are modified. Only cap face physical tags and corresponding solver constraints change. The original verified EONMesh bundle is immutable. The derived case is separate and its readback rederives every edit from the original.

Run:
```
python -m eonmedimage.exchange.fixed_ports prepare SOURCE_MESH SPEC.json NEW_CASE
python -m eonmedimage.exchange.fixed_ports check SOURCE_MESH NEW_CASE
```
Spec fields: reviewed=true, cap_policy (strict or reviewed_clamped_annulus), minimum_area_fraction, ordered pressure_tags including all original caps, physics with dt/steps/density/viscosity/solid_density/young/poisson, explicit solver controls. See the fixture in tests/test_medimg_fixed_ports.py. No input inferred from anatomy.

## Independent audit
The generic inward-volume ledger checks arbitrary reviewed multi-domain junctions, individual per-port held static pressure work, per-domain storage continuity, secant-volume residuals and total drift. Domain inventories are counted once, not once per port. Reject cancelling junction errors even when a global volume sum looks correct. It does not certify total energy or temporal convergence. Real native 3D runtime and any 0D–1D–3D integration remain separately gated on the upstream adapter and new receipts.

The full MEDIMG-51–60 native 0D/1D run 49117995920 passed 24 short macro windows; do not count it as full cardiac periodic convergence. Historical 40 CTA reference-mask receipts remain unchanged.
