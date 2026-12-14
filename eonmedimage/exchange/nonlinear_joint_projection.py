"""Bounded detached nonlinear geometry/velocity compatibility correction.

The damped joint Newton iteration is a search, not an acceptance gate.
Publish only candidates passing the original finite-volume and strict
mass-metric cap/divergence recovery on the corrected geometry.
"""
import math

import numpy as np

from .ale_kinematic_projection import (
    LIMIT, accepted_coordinates, volume_data, with_geometry)
from .cap_flux_projection import recover_flux_velocity
from .joint_kinematic_tangent import geometry_jacobian
from .state_chart import expand


_GEOMETRY_ERRORS = {"accepted geometry inverted", "degenerate tetrahedron"}
_RECOVERY_ERRORS = {
    "incompatible velocity constraints", "incompatible zero constraint row",
    "ambiguous constraint rank", "independent cap integral recovery failed",
    "independent cell divergence recovery failed",
}


def _norm(a):
    return float(np.linalg.norm(a))


def _scatter_velocity(chart, physical, velocity):
    out = np.array(physical, float, copy=True)
    f, s = sorted(chart.fluid_ids), sorted(chart.solid_ids)
    out[f,:3] = expand(chart.fu,velocity)[f]
    out[s,7:10] = expand(chart.sv,velocity)[s]
    return out


def damped_step(jacobian, residual):
    """Scaled, damped minimum-norm least-squares search direction.

    No numerical rank is asserted, and no residual from this search is
    used in place of the strict physical acceptance checks.
    """
    A, r = np.asarray(jacobian,float), np.asarray(residual,float)
    if (A.ndim!=2 or not A.size or A.size>LIMIT or r.shape!=(len(A),)
            or not np.isfinite(A).all() or not np.isfinite(r).all()):
        raise ValueError("invalid bounded joint Newton system")
    U,s,Vh = np.linalg.svd(A,full_matrices=False)
    damping = 1e-10*max(1.,float(s[0]))
    step = -Vh.T@((s/(s*s+damping*damping))*(U.T@r))
    if not np.isfinite(step).all():
        raise ValueError("nonfinite joint Newton step")
    return step,{"damping":damping,
                 "singular_value_max":float(s[0]),
                 "singular_value_min":float(s[-1])}


def correct_joint_candidate(chart,physical,solid_d,extension,wall,dv,
                            amplitude_m,fluid_density,solid_density,
                            *,max_iterations=12):
    """Correct a signed nonzero wall predictor within fixed search budgets.

    The unknowns are dimensionless wall and velocity increments. The wall
    remains within 25% of the original predictor amplitude. No trial may
    change pressure, matching aliases, or prescribed components. Geometry
    uses the original harmonic extension. A final independent finite
    volume check and the existing strict cap/divergence projection are
    required even when the nonlinear merit is tiny.
    """
    wall,dv = np.asarray(wall,float),np.asarray(dv,float)
    eps=abs(float(amplitude_m))
    if (not math.isfinite(eps) or eps<=0
            or type(max_iterations) is not int or not 1<=max_iterations<=24
            or not math.isfinite(fluid_density) or fluid_density<=0
            or not math.isfinite(solid_density) or solid_density<=0):
        raise ValueError("invalid bounded joint correction controls")
    v0,g0=accepted_coordinates(chart,physical,solid_d)
    nw,nv=len(extension.wall),len(v0)
    if (wall.shape!=(nw,) or dv.shape!=(nv,) or not np.isfinite(wall).all()
            or not np.isfinite(dv).all() or not np.isclose(_norm(wall),1.,rtol=0,atol=1e-10)):
        raise ValueError("normalized finite joint tangent required")
    B0,J0,V0g=geometry_jacobian(chart,physical,solid_d,extension)
    V0=volume_data(chart,physical,solid_d)["volume_m3"]
    x0=chart.coordinates(physical,solid_d)[0][sorted(chart.fluid_ids)]
    length=_norm(np.ptp(x0,axis=0))
    speed=max(_norm(v0),1e-12)
    uscale=max(eps*_norm(dv),eps*speed/length)
    if not math.isfinite(uscale) or uscale<=0:
        raise ValueError("invalid joint velocity scale")
    sign=1. if amplitude_m>0 else -1.
    seed=sign*wall
    vseed=amplitude_m*dv/uscale
    history=[]
    summary={"amplitude_m":float(amplitude_m),"velocity_scale_m_s":uscale,
             "wall_correction_budget_m":.25*eps,"velocity_correction_budget_m_s":3*uscale,
             "history":history,"native_checkpoint_modified":False,
             "native_dae_qualified":False}
    def reject(reason):
        return {**summary,"state":"REJECTED_NONLINEAR_CANDIDATE",
                "reason":reason,"finite_candidate_qualified":False},None
    # Do not permit an ill-conditioned predictor to induce a large change.
    if eps>.1*length or 3*uscale>.25*speed:
        return reject("predictor exceeds reviewed length or velocity budget")
    translations=np.array([[float(chart.geometry_keys[i][2]==c)
                            for i in extension.wall] for c in (1,2)])
    norms=np.linalg.norm(translations,axis=1)
    translations=translations[norms>0]/norms[norms>0,None]
    if _norm(translations@seed)>1e-10:
        raise ValueError("joint predictor contains excluded translation")
    # Fixed row scales used only for the nonlinear search. Divergence and
    # cap flux have different units; do not compare their raw magnitudes.
    nr=len(B0)
    ncell=len(chart.fluid)
    units=np.r_[np.full(ncell,uscale/length),
                np.full(nr-ncell,uscale*length**2)]
    scale=np.maximum(np.hypot(np.linalg.norm(eps*J0,axis=1),
                              np.linalg.norm(uscale*B0,axis=1)),
                     np.finfo(float).eps*units)
    volscale=max(eps*_norm(V0g),eps*length**2)
    if (max(nr+1+len(translations),nw+nv)*(nw+nv)>LIMIT
            or not np.isfinite(scale).all() or np.any(scale<=0)
            or not math.isfinite(volscale) or volscale<=0):
        raise ValueError("invalid joint Newton scaling or matrix budget")

    def evaluate(y):
        q=extension.extend(eps*y[:nw])
        a,d=with_geometry(chart,physical,solid_d,q)
        trial=_scatter_velocity(chart,a,v0+uscale*y[nw:])
        v,_=accepted_coordinates(chart,trial,d)
        B,J,Vg=geometry_jacobian(chart,trial,d,extension)
        vm=volume_data(chart,trial,d)
        # Cancellation-aware difference relative to the accepted state.
        defect=(B-B0)@v0+B@(v-v0)
        residual=np.r_[defect/scale,(vm["volume_m3"]-V0)/volscale,
                       translations@(y[:nw]-seed)]
        jac=np.vstack((np.hstack((eps*J,uscale*B))/scale[:,None],
                       np.r_[eps*Vg/volscale,np.zeros(nv)][None,:],
                       np.hstack((translations,np.zeros((len(translations),nv))))))
        if not np.isfinite(residual).all() or not np.isfinite(jac).all():
            raise ValueError("nonfinite joint nonlinear residual")
        return a,d,q,vm,residual,jac

    y=np.r_[seed,vseed]
    try:
        current=evaluate(y)
    except ValueError as exc:
        if str(exc) not in _GEOMETRY_ERRORS:
            raise
        return reject(str(exc))
    for iteration in range(max_iterations+1):
        a,d,q,vm,r,J=current
        merit=_norm(r)
        item={"iteration":iteration,"scaled_merit_l2":merit,
              "volume_defect_m3":vm["volume_m3"]-V0,
              "wall_correction_m":eps*_norm(y[:nw]-seed)}
        history.append(item)
        # Independent physical acceptance, not the scaled search merit.
        if abs(vm["volume_m3"]-V0)<=5e-13*V0:
            x1=chart.coordinates(a,d)[0][sorted(chart.fluid_ids)]
            change=x1-x0
            centered=change-change.mean(axis=0)
            harmonic=_norm(extension.free_residual(q))
            harmonic_limit=1e-10*max(_norm(extension.K@q),np.finfo(float).tiny)
            if (harmonic<=harmonic_limit and _norm(centered)>1e-8*eps
                    and _norm(translations@y[:nw])<=1e-10):
                try:
                    # Final velocity is recomputed by the existing strict
                    # mass-metric projection, not by the Newton iterate.
                    out,repair=recover_flux_velocity(chart,physical,solid_d,a,d,
                                                     fluid_density,solid_density)
                except ValueError as exc:
                    if str(exc) not in _RECOVERY_ERRORS:
                        raise
                    item["strict_recovery_rejection"]=str(exc)
                else:
                    w,_=accepted_coordinates(chart,out,d)
                    delta=_norm(w-v0)
                    if delta<=3*uscale:
                        return {**summary,"state":"DETACHED_NONLINEAR_KINEMATIC_CANDIDATE",
                                "finite_candidate_qualified":True,
                                "volume_tolerance_m3":5e-13*V0,
                                "volume_defect_m3":vm["volume_m3"]-V0,
                                "min_fluid_j":vm["min_fluid_j"],"min_solid_j":vm["min_solid_j"],
                                "harmonic_residual":harmonic,"harmonic_limit":harmonic_limit,
                                "centered_fluid_displacement_l2_m":_norm(centered),
                                "wall_correction_m":eps*_norm(y[:nw]-seed),
                                "final_velocity_increment_l2_m_s":delta,
                                "strict_velocity_recovery":repair},(out,d,q)
                    item["strict_recovery_rejection"]="velocity budget exceeded"
            else:
                item["strict_recovery_rejection"]="harmonic, shape or translation gate"
        if iteration==max_iterations:
            break
        step,diag=damped_step(J,r)
        item.update(diag)
        accepted=False
        for k in range(20):
            factor=.5**k
            trial=y+factor*step
            if (_norm(trial[:nw]-seed)>.25 or _norm(trial[nw:]-vseed)>2.):
                continue
            try:
                evaluated=evaluate(trial)
            except ValueError as exc:
                if str(exc) not in _GEOMETRY_ERRORS:
                    raise
                continue
            if _norm(evaluated[4])<merit:
                y,current=trial,evaluated
                item["accepted_step_factor"]=factor
                accepted=True
                break
        if not accepted:
            return reject("bounded line search did not reduce the full residual")
    return reject("iteration budget exhausted without strict finite recovery")
