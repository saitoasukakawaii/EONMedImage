"""Read-only verification of detached nonlinear kinematic operands.

The producer/corrector and its flux recovery are intentionally not imported.
This verifies physical admissibility, not optimality or native equilibrium.
"""
import math

import numpy as np

from .ale_kinematic_projection import LIMIT, accepted_coordinates, laplace_extension


def _norm(x):
    return float(np.linalg.norm(x))


def _require(test, label):
    if not test:
        raise ValueError(label)


def _geometry(chart, a, d):
    # Shared chart validation is a layout/alias gate, not a projection solve.
    x, _, _, _, _ = chart.coordinates(a, d)
    cells = chart.fluid
    edges = (x[cells[:, 1:]] - x[cells[:, :1]]).transpose(0, 2, 1)
    # Independent signed triple products and shape gradients.
    e0, e1, e2 = (edges[:, :, i] for i in range(3))
    det = np.einsum("ij,ij->i", e0, np.cross(e1, e2))
    grad = np.stack((np.cross(e1, e2), np.cross(e2, e0),
                     np.cross(e0, e1)), axis=1) / det[:, None, None]
    grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
    return x, math.fsum((abs(det)/6).tolist()), grad


def _physical_rows(chart, a, d):
    x, volume, gradients = _geometry(chart, a, d)
    n = len(chart.velocity_keys)
    _require((len(chart.fluid)+len(chart.cap))*n <= LIMIT,
             "independent row budget exceeded")
    rows = np.zeros((len(chart.fluid)+len(chart.cap), n))
    values = []
    for i, (nodes, grad) in enumerate(zip(chart.fluid, gradients)):
        idx = chart.fu[nodes].ravel()
        mask = idx >= 0
        np.add.at(rows[i], idx[mask], grad.ravel()[mask])
        values.append(math.fsum((grad*a[nodes, :3]).ravel().tolist()))
    for i, (tag, faces) in enumerate(sorted(chart.cap.items()), len(chart.fluid)):
        q = []
        sign = -1. if tag == 1 else 1.
        for face in faces:
            p0,p1,p2 = x[face]
            normal = np.cross(p1-p0,p2-p0)/2
            _require(normal[0] != 0 and np.all(normal[1:] == 0),
                     "invalid Cartesian cap area")
            owner = [t for t in chart.fluid if set(face) <= set(t)]
            _require(len(owner) == 1, "invalid cap ownership")
            interior = next(j for j in owner[0] if j not in face)
            _require(sign*(x[interior,0]-p0[0]) < 0, "invalid outward cap sign")
            coefficient = sign*abs(normal[0])/3
            idx = chart.fu[face,0]
            mask = idx >= 0
            np.add.at(rows[i],idx[mask],coefficient)
            q.append(coefficient*math.fsum(a[face,0].tolist()))
        values.append(math.fsum(q))
    _require(np.isfinite(rows).all() and np.isfinite(values).all()
             and math.isfinite(volume) and volume > 0, "nonfinite physical operands")
    return x, volume, rows, np.asarray(values)


def _scatter(index, q):
    result = np.zeros(index.shape)
    mask = index >= 0
    result[mask] = q[index[mask]]
    return result


def verify_candidate(chart, source, source_d, candidate, candidate_d, q,
                     wall, dv, amplitude_m):
    """Recompute the original finite kinematic budgets from raw operands."""
    a,d,b,e,q,wall,dv = map(lambda v: np.asarray(v,float),
                           (source,source_d,candidate,candidate_d,q,wall,dv))
    v,_ = accepted_coordinates(chart,a,d)
    w,_ = accepted_coordinates(chart,b,e)
    ext = laplace_extension(chart)
    eps = abs(float(amplitude_m))
    _require(math.isfinite(eps) and eps > 0 and q.shape == (len(chart.geometry_keys),)
             and wall.shape == (len(ext.wall),) and dv.shape == v.shape
             and all(np.isfinite(z).all() for z in (q,wall,dv))
             and abs(_norm(wall)-1) <= 1e-10, "invalid independent predictor")
    F,S = sorted(chart.fluid_ids),sorted(chart.solid_ids)
    expected_a,expected_d = a.copy(),d.copy()
    expected_a[F,4:7] += _scatter(chart.md,q)[F]
    expected_d[S] += _scatter(chart.sd,q)[S]
    expected_a[F,:3] = _scatter(chart.fu,w)[F]
    expected_a[S,7:10] = _scatter(chart.sv,w)[S]
    _require(np.array_equal(b,expected_a) and np.array_equal(e,expected_d),
             "candidate field/increment binding mismatch")
    x0,V0,R0,Q0 = _physical_rows(chart,a,d)
    x1,V1,R1,Q1 = _physical_rows(chart,b,e)
    length = _norm(np.ptp(x0[F],axis=0))
    speed = max(_norm(v),1e-12)
    uscale = max(eps*_norm(dv),eps*speed/length)
    _require(math.isfinite(uscale) and uscale > 0 and eps <= .1*length
             and 3*uscale <= .25*speed, "predictor budget exceeded")
    seed = math.copysign(1.,amplitude_m)*wall
    # Check the dimensionless signed wall increment as in the original gate.
    _require(_norm(q[ext.wall]/eps-seed) <= .25,
             "signed wall budget exceeded")
    rows = []
    for component in (1,2):
        row = np.array([float(chart.geometry_keys[i][2]==component) for i in ext.wall])
        if _norm(row):
            rows.append(row/_norm(row))
    if rows:
        T = np.asarray(rows)
        _require(_norm(T@seed) <= 1e-10 and _norm(T@(q[ext.wall]/eps)) <= 1e-10,
                 "excluded wall translation")
    Kq = ext.K@q
    harmonic = _norm(Kq[ext.interior])
    _require(harmonic <= 1e-10*max(_norm(Kq),np.finfo(float).tiny),
             "harmonic extension defect")
    centered = x1[F]-x0[F]
    centered -= centered.mean(axis=0)
    _require(_norm(centered)>1e-8*eps, "negligible centered fluid shape change")
    _require(abs(V1-V0)<=5e-13*V0, "finite volume defect")
    delta = w-v
    _require(_norm(delta)<=3*uscale, "final velocity budget exceeded")
    # Rebuild row scales from independently assembled physical constraints.
    bound = (5e-9*np.maximum(np.maximum(abs(R0)@abs(v),abs(R1)@abs(w)),
                              np.finfo(float).tiny)
             +64*np.finfo(float).eps*np.linalg.norm(R1,axis=1)*_norm(delta))
    defect = abs(Q1-Q0)
    _require(np.isfinite(bound).all() and np.isfinite(defect).all()
             and np.all(defect <= bound), "independent cap/divergence defect")
    return {"volume_defect_m3":V1-V0,"volume_budget_m3":5e-13*V0,
            "wall_correction_m":eps*_norm(q[ext.wall]/eps-seed),
            "velocity_increment_l2_m_s":_norm(delta),
            "velocity_budget_m_s":3*uscale,"harmonic_residual":harmonic,
            "cell_divergence_defects_s_inv":defect[:len(chart.fluid)].tolist(),
            "cell_divergence_budgets_s_inv":bound[:len(chart.fluid)].tolist(),
            "cap_flux_defects_m3_s":defect[len(chart.fluid):].tolist(),
            "cap_flux_budgets_m3_s":bound[len(chart.fluid):].tolist(),
            "native_dae_qualified":False}
