"""Detached P1 cap-integral preserving alternative to nodal-normal projection.

All fields are in SI. This does not solve native pressure/momentum or
reconstruct past time levels, and does not relax the cell divergence target.
"""
import numpy as np

from .ale_kinematic_projection import (
    LIMIT, accepted_coordinates, cap_flux_audit, minimum_metric_correction,
    velocity_constraints, velocity_mass)
from .state_chart import expand


def cap_flux_rows(chart, physical, solid_d):
    """Map independent velocity coordinates to outward physical cap flux.

    The existing independent quadrature checks current Cartesian geometry
    and the unique owning fluid tetrahedron, including face orientation.
    """
    cap_flux_audit(chart, physical, solid_d, physical, solid_d)
    x = chart.coordinates(physical, solid_d)[0]
    tags = tuple(sorted(chart.cap))
    n = len(chart.velocity_keys)
    if len(tags)*n > LIMIT:
        raise ValueError("cap flux matrix budget exceeded")
    rows = np.zeros((len(tags), n))
    for i, tag in enumerate(tags):
        sign = -1 if tag == 1 else 1
        for face in chart.cap[tag]:
            a, b, c = x[face]
            area = abs((b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]))/2
            indices = chart.fu[face, 0]
            active = indices >= 0
            np.add.at(rows[i], indices[active], sign*area/3)
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite cap flux rows")
    return tags, rows


def _projection_roundoff(rows, delta):
    """SI row-wise roundoff scale for a dense metric projection.

    The dense SVD/triangular solve can introduce roundoff-sized components
    even in rows with exactly zero physical source and correction support.
    Use the row norm times the full correction norm, not a dimensionless
    absolute floor or a relaxed physical residual tolerance.
    """
    return 64*np.finfo(float).eps*np.linalg.norm(rows, axis=1)*np.linalg.norm(delta)


def _check(got, want, scale, relative, label, *, roundoff=0.):
    err = np.abs(np.asarray(got)-np.asarray(want))
    bound = relative*np.maximum(np.asarray(scale), np.finfo(float).tiny)+roundoff
    if not np.isfinite(err).all() or not np.isfinite(bound).all() or np.any(err > bound):
        raise ValueError(label)
    return err, bound


def recover_flux_velocity(chart, old_physical, old_solid, new_physical, new_solid,
                          fluid_density, solid_density):
    """Recover velocity preserving each cap integral and each cell divergence.

    Unlike the existing nodal-normal recovery, this permits a change in
    unconstrained cap-normal nodal velocities. Solid fixed values and
    shared trace aliases remain enforced. Incompatibility is explicit.
    """
    v, _ = accepted_coordinates(chart, old_physical, old_solid)
    w0, _ = accepted_coordinates(chart, new_physical, new_solid)
    if not np.array_equal(v, w0):
        raise ValueError("geometry stage already changed velocity")
    A0, C0 = velocity_constraints(chart, old_physical, old_solid)
    A1, C1 = velocity_constraints(chart, new_physical, new_solid)
    tags0, F0 = cap_flux_rows(chart, old_physical, old_solid)
    tags1, F1 = cap_flux_rows(chart, new_physical, new_solid)
    if tags0 != tags1 or not np.array_equal(C0, C1):
        raise ValueError("cap topology changed")
    if (len(A1)+len(F1))*len(v) > LIMIT:
        raise ValueError("augmented flux constraint budget exceeded")
    before = cap_flux_audit(chart, old_physical, old_solid, new_physical, new_solid)
    target = np.array([before["ports"][str(k)]["accepted_outward_flux_m3_s"] for k in tags0])
    geometry_flux = np.array([before["ports"][str(k)]["geometry_only_outward_flux_m3_s"] for k in tags0])
    scale0, scale1 = np.abs(F0)@np.abs(v), np.abs(F1)@np.abs(v)
    _check(F0@v, target, scale0, 1e-12, "accepted cap row/quadrature mismatch")
    _check(F1@v, geometry_flux, scale1, 1e-12, "current cap row/quadrature mismatch")
    # Form small differences before applying the source velocity. This
    # avoids cancellation of separately evaluated large fluxes.
    rhs = np.concatenate(((A0-A1)@v, (F0-F1)@v))
    M = velocity_mass(chart, new_physical, new_solid, fluid_density, solid_density)
    delta, report = minimum_metric_correction(np.vstack((A1, F1)), rhs, M)
    w = v+delta
    out = np.array(new_physical, dtype=float, copy=True)
    F, S = sorted(chart.fluid_ids), sorted(chart.solid_ids)
    out[F, :3] = expand(chart.fu, w)[F]
    out[S, 7:10] = expand(chart.sv, w)[S]
    got, _ = accepted_coordinates(chart, out, new_solid)
    if not np.array_equal(w, got) or not np.array_equal(out[:, 3:7], np.asarray(new_physical)[:, 3:7]):
        raise ValueError("projection changed nonvelocity fields or aliases")
    audit = cap_flux_audit(chart, old_physical, old_solid, out, new_solid)
    actual = np.array([audit["ports"][str(k)]["repaired_outward_flux_m3_s"] for k in tags0])
    flux_error, flux_bound = _check(actual, target, np.maximum(scale0, np.abs(F1)@np.abs(got)),
                                   5e-9, "independent cap integral recovery failed",
                                   roundoff=_projection_roundoff(F1, delta))
    div_error, div_bound = _check(A1@got, A0@v,
                                 np.maximum(np.abs(A0)@np.abs(v), np.abs(A1)@np.abs(got)),
                                 5e-9, "independent cell divergence recovery failed",
                                 roundoff=_projection_roundoff(A1, delta))
    # With all cap normal DOFs fixed, changing cap area can make the
    # accepted flux unattainable even before the divergence constraints.
    fixed_cap_defect = geometry_flux-target
    fixed_cap_budget = 1e-12*np.maximum(np.maximum(scale0, scale1), np.finfo(float).tiny)
    return out, {
        **report, "cap_tags": list(tags0),
        "cell_divergence_max_defect_s_inv": float(np.max(div_error)),
        "cell_divergence_max_budget_s_inv": float(np.max(div_bound)),
        "cap_flux_absolute_defects_m3_s": flux_error.tolist(),
        "cap_flux_budgets_m3_s": flux_bound.tolist(),
        "fixed_normal_flux_defects_m3_s": fixed_cap_defect.tolist(),
        "fixed_normal_flux_targets_compatible": bool(np.all(np.abs(fixed_cap_defect) <= fixed_cap_budget)),
        "cap_normal_velocity_change_l2_m_s": float(np.linalg.norm(C1@(got-v))),
        "velocity_correction_l2_m_s": float(np.linalg.norm(delta)),
        "pressure_unchanged": True, "cap_flux_audit": audit,
        "native_checkpoint_modified": False, "native_dae_qualified": False,
        "scope": "instantaneous cap-integral and cell divergence kinematic recovery only",
    }
