# MEDIMG-111–114: reference-field errors and observed cycle modal differences

## Source evidence and native diagnostic repair

PR #52's matched-study preparation and general validation CI passed and
the PR was merged. PR #49's first native diagnostic run 49180611809
built and solved its first trial but the new scratch PETSc action vector
rejected the eliminated-row sentinel -1. The repair is committed on
#49 and the native CI has been triggered again. This is an assembly
diagnostic defect, not a change to the governing equations, a measured
instability mechanism, or a relaxation of either Jv tolerance.

## 111–113: cross-grid full-field comparison

Use the verified baseline/axial-fine/axial-finer archives of the frozen
matched study, not matching node numbers on different grids:

    python scripts/active_cross_grid_fields.py STUDY OUTPUT --expected-sha256 PLAN_SHA256

After replaying the original evidence gates, locate quadrature points
in each reference-domain mesh with tetrahedral barycentric coordinates.
Reject uncovered quadrature points, multiple strict interiors at sampled
points, degenerate tetrahedra and unequal reference volume. No nearest
node fallback or extrapolation. Retain missing and invalid arms.

For velocity, pressure, ALE displacement, solid displacement and solid
velocity, report volume/time averaged squared differences, symmetric
relative L2, sampled maxima and per-phase RMS. Integrate once using
each grid's degree-two Tet4 rule (four positive-weight points per cell);
report disagreement between the two estimates. The squared difference
is integrated exactly on a common P1 partition, but a cell can cross
the other grid's internal faces. This is not an exact common-refinement
integral, a rigorous quadrature error bound, or a global overlap proof.
The measures are in the shared reference domain, not a comparison
of Eulerian fields at equal deformed spatial coordinates. Compare
the common third beat and, only for two passed arms, the last
independently qualified periodic beat. No new convergence tolerance
or full 3D/isotropic spatial order is asserted.

## 114: observed modal differences

    python scripts/active_cycle_modal_differences.py ARCHIVE --expected-manifest-sha256 ARCHIVE_SHA256

For each complete accepted beat, fit the same reference solid rigid
modes to displacement and velocity, then compare phase-matched axial
angle and angular-rate differences. Report the joint period-scaled
RMS and the successive difference-vector norm ratio, signed projection
ratio and cosine; a zero previous difference has no defined ratio.
These are observations from a single trajectory, not a derivative
of a periodic return map. The original full-state periodic acceptance
remains separate and unchanged.

Regression tests use affine fields on differently subdivided tetrahedra,
an interior hat function, coverage errors and manufactured modal
histories. No actual new native run or verified Floquet multiplier is
claimed. MEDIMG-115–120 still require a reviewed, admissible independent
perturbation/restart interface, matched complete perturbed-cycle
receipts, finite-difference convergence and a coupled return-map
stability analysis. Reuse the accepted unperturbed archive rather than
repeating its original full-cycle solve.
