"""Read-only rank and range-compatibility diagnostics for cap kinematics.

Whiten by the kinetic metric and normalize each nonzero constraint row
before comparing the right-hand side to the numerical column space.
Never substitute a least-squares state for an incompatible constraint.
"""
import math

import numpy as np

from .ale_kinematic_projection import (
    LIMIT, accepted_coordinates, velocity_constraints, velocity_mass)
from .cap_flux_projection import cap_flux_rows


def diagnose_constraints(matrix, target, metric, labels):
    """Return an auditable numerical left-null obstruction, not a solution.

    The rank and residual thresholds match minimum_metric_correction.
    The least-squares residual is reported in normalized energy coordinates
    and in original row units; neither is used to relax physical constraints.
    """
    a, b, m = (np.asarray(x, dtype=float) for x in (matrix, target, metric))
    if a.ndim != 2 or not a.size or a.size > LIMIT:
        raise ValueError("invalid bounded constraint matrix")
    nr, nc = a.shape
    if (b.shape != (nr,) or m.shape != (nc,nc) or m.size > LIMIT
            or not all(np.isfinite(x).all() for x in (a,b,m))
            or not np.allclose(m,m.T,rtol=1e-13,atol=0)):
        raise ValueError("invalid constraint target or kinetic metric")
    labels = list(labels)
    if (len(labels) != nr or not all(isinstance(x,str) and x for x in labels)
            or len(set(labels)) != nr):
        raise ValueError("unique constraint row labels required")
    try:
        L = np.linalg.cholesky(m)
    except np.linalg.LinAlgError as exc:
        raise ValueError("nonpositive kinetic metric") from exc
    whitened = np.linalg.solve(L,a.T).T
    scale = np.linalg.norm(whitened,axis=1)
    if not np.isfinite(scale).all():
        raise ValueError("nonfinite metric row scales")
    active = scale > 0.
    if np.any(np.any(a != 0.,axis=1) & ~active):
        raise ValueError("metric row scale underflow")
    zero_bad = np.flatnonzero(~active & (b != 0.))
    report = {"rows":nr,"velocity_coordinates":nc,
              "zero_rows":[labels[i] for i in np.flatnonzero(~active)],
              "incompatible_zero_rows":[{"row":labels[i],"target":float(b[i])}
                                        for i in zero_bad],
              "rank_rtol":1e-11,"residual_rtol":1e-9}
    if len(zero_bad):
        return {**report,"state":"INCOMPATIBLE_ZERO_ROW",
                "rank":None,"witness":None,
                "scope":"zero constraint row has a nonzero physical target"}
    if not active.any():
        return {**report,"state":"COMPATIBLE","rank":0,
                "left_nullity":nr,"right_nullity":nc,
                "witness":None,"scaled_residual_l2":0.,
                "scaled_residual_limit":0.}
    C = whitened[active]/scale[active,None]
    h = b[active]/scale[active]
    if not np.isfinite(C).all() or not np.isfinite(h).all():
        raise ValueError("nonfinite normalized constraint system")
    U,s,Vh = np.linalg.svd(C,full_matrices=False)
    cutoff = 1e-11*float(s[0])
    rank = int(np.count_nonzero(s > cutoff))
    report.update({"rank":rank,"left_nullity":nr-rank,
                   "active_left_nullity":int(np.count_nonzero(active))-rank,
                   "right_nullity":nc-rank,"singular_values":s.tolist(),
                   "rank_cutoff":cutoff,
                   "ambiguous_singular_values":s[(s>=cutoff/10)&(s<=10*cutoff)].tolist()})
    if report["ambiguous_singular_values"]:
        return {**report,"state":"AMBIGUOUS_RANK","witness":None}
    # Independently compute the orthogonal range defect, and also evaluate
    # the production-equivalent truncated SVD residual. Do not return z as
    # a candidate velocity, even when the residual happens to be small.
    Ur = U[:,:rank]
    coeff = Ur.T@h
    defect = h-Ur@coeff
    z = Vh[:rank].T@(coeff/s[:rank])
    residual = h-C@z
    hnorm = float(np.linalg.norm(h))
    error = float(np.linalg.norm(residual))
    defect_norm = float(np.linalg.norm(defect))
    limit = 1e-9*max(hnorm,np.finfo(float).tiny)
    if not all(math.isfinite(x) for x in (hnorm,error,defect_norm,limit)):
        raise ValueError("nonfinite compatibility residual")
    active_indices = np.flatnonzero(active)
    rows = [{"row":labels[i],"metric_row_scale":float(scale[i]),
             "target":float(b[i]),"range_defect_scaled":float(defect[j]),
             "range_defect_physical":float(defect[j]*scale[i])}
            for j,i in enumerate(active_indices)]
    witness = None
    if error > limit and defect_norm > 0.:
        y = defect/defect_norm
        dual = float(np.linalg.norm(C.T@y))
        action = float(y@h)
        if not math.isfinite(dual) or not math.isfinite(action):
            raise ValueError("nonfinite left-null obstruction")
        # Report the quality of the numerical witness explicitly. A small
        # discarded singular mode is not asserted to be an exact null mode.
        witness = {"scaled_row_weights":y.tolist(),"row_labels":[labels[i] for i in active_indices],
                   "normalized_transpose_action_l2":dual/float(s[0]),
                   "target_action":action,
                   "rank_relative_bound":1e-11,
                   "is_numerical_witness":bool(dual<=2*cutoff and abs(action)>limit)}
    return {**report,"state":"COMPATIBLE" if error<=limit else "INCOMPATIBLE_RANGE",
            "scaled_target_l2":hnorm,"scaled_residual_l2":error,
            "scaled_residual_limit":limit,"orthogonal_range_defect_l2":defect_norm,
            "active_rows":rows,"witness":witness,
            "scope":"numerical range diagnostic only; no recovered velocity or DAE qualification"}


def diagnose_cap_constraints(chart, old_physical, old_solid, new_physical,
                             new_solid, fluid_density, solid_density):
    """Reconstruct the exact reviewed cell-divergence/cap-integral system."""
    v,_ = accepted_coordinates(chart,old_physical,old_solid)
    w,_ = accepted_coordinates(chart,new_physical,new_solid)
    if not np.array_equal(v,w):
        raise ValueError("geometry stage already changed velocity")
    A0,C0 = velocity_constraints(chart,old_physical,old_solid)
    A1,C1 = velocity_constraints(chart,new_physical,new_solid)
    tags0,F0 = cap_flux_rows(chart,old_physical,old_solid)
    tags1,F1 = cap_flux_rows(chart,new_physical,new_solid)
    if tags0 != tags1 or not np.array_equal(C0,C1):
        raise ValueError("cap topology changed")
    if (len(A1)+len(F1))*len(v)>LIMIT:
        raise ValueError("augmented flux constraint budget exceeded")
    M = velocity_mass(chart,new_physical,new_solid,fluid_density,solid_density)
    labels = [f"cell_divergence:{i}" for i in range(len(A1))]
    labels += [f"outward_cap_flux:{tag}" for tag in tags1]
    report = diagnose_constraints(np.vstack((A1,F1)),
                                  np.concatenate(((A0-A1)@v,(F0-F1)@v)),M,labels)
    return {**report,"cell_rows":len(A1),"cap_tags":list(tags1),
            "physical_target_units":{"cell_divergence":"s^-1","outward_cap_flux":"m^3/s"},
            "native_checkpoint_modified":False,"native_dae_qualified":False}
