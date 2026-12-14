"""First-order joint geometry/velocity tangent for reviewed P1 cap kinematics.

This selects detached directions only. Finite changes must still pass the
existing exact-geometry volume and cap/divergence projection gates.
"""
import numpy as np

from .ale_kinematic_projection import (
    LIMIT, accepted_coordinates, volume_data, velocity_constraints)
from .cap_flux_projection import cap_flux_rows
from .state_chart import expand


def geometry_jacobian(chart, physical, solid_d, extension):
    """Analytic fixed-velocity derivative of divergence and cap flux.

    If G is the current velocity gradient and H the displacement gradient,
    the derivative of divergence is -tr(G H). On fixed Cartesian caps,
    differentiate the signed yz triangle area, preserving outward sign.
    Return derivatives with respect to independent harmonic wall increments.
    """
    v, _ = accepted_coordinates(chart,physical,solid_d)
    x, _, _, _, grad = chart.coordinates(physical,solid_d)
    u = expand(chart.fu,v)
    A,_ = velocity_constraints(chart,physical,solid_d)
    tags,F = cap_flux_rows(chart,physical,solid_d)
    B = np.vstack((A,F))
    ng,nw = len(chart.geometry_keys),len(extension.wall)
    E = np.asarray(extension.E,float)
    if (E.shape != (ng,nw) or not nw or not np.isfinite(E).all()
            or len(B)*max(ng,nw)>LIMIT):
        raise ValueError("invalid joint geometry derivative budget")
    J = np.zeros((len(B),ng))
    for i,(ids,g) in enumerate(zip(chart.fluid,grad)):
        G = u[ids].T@g
        coeff = -(g@G)
        idx = chart.md[ids].ravel()
        keep = idx>=0
        np.add.at(J[i],idx[keep],coeff.ravel()[keep])
    for row,tag in enumerate(tags,start=len(A)):
        sign = -1. if tag==1 else 1.
        for ids in chart.cap[tag]:
            y,z = x[ids,1],x[ids,2]
            cross = (y[1]-y[0])*(z[2]-z[0])-(y[2]-y[0])*(z[1]-z[0])
            if cross==0.:
                raise ValueError("degenerate cap derivative")
            factor = sign*np.sign(cross)*np.mean(u[ids,0])*.5
            dy = factor*np.array([z[1]-z[2],z[2]-z[0],z[0]-z[1]])
            dz = factor*np.array([y[2]-y[1],y[0]-y[2],y[1]-y[0]])
            for comp,values in ((1,dy),(2,dz)):
                idx=chart.md[ids,comp]
                keep=idx>=0
                np.add.at(J[row],idx[keep],values[keep])
    V = volume_data(chart,physical,solid_d)["gradient"]@E
    J = J@E
    if not all(np.isfinite(x).all() for x in (B,J,V)):
        raise ValueError("nonfinite joint geometry Jacobian")
    return B,J,V


def _rank_interval(s, cutoff):
    """Retain the original decade-wide ambiguity band, without selecting a rank."""
    uncertain = (s>=cutoff/10)&(s<=10*cutoff)
    lower = int(np.count_nonzero(s>10*cutoff))
    upper = int(np.count_nonzero(s>=cutoff/10))
    return {"cutoff":float(cutoff), "rank_lower":lower, "rank_upper":upper,
            "ambiguous_singular_values":s[uncertain].tolist()}


def _wall_seed_projection(R, raw):
    """Exclude even the ambiguous wall modes: a stricter trial subspace.

    No exact rank is asserted when the spectrum intersects the ambiguity
    band. This is a conservative numerical screen, not a resolved rank
    or permission to relax the subsequent full residual and finite gates.
    """
    if not len(R):
        return raw.copy(), np.empty(0), {
            "cutoff":0., "rank_lower":0, "rank_upper":0,
            "ambiguous_singular_values":[],
        }
    _,t,W=np.linalg.svd(R,full_matrices=False)
    interval=_rank_interval(t,1e-10*max(1.,float(t[0])))
    rowspace=W[:interval["rank_upper"]]
    projected=raw-rowspace.T@(rowspace@raw)
    return projected,t,interval


def select_tangent(B, J, volume, raw, *, length_scale_m, velocity_scale_m_s,
                   exclude=None):
    """Project a wall seed onto the geometry directions admitting velocity repair.

    Use dimensionless unknowns, normalize physical rows jointly, eliminate
    the velocity range using a thin SVD, and retain the independent volume
    condition. Optional excluded wall directions (e.g. translations) are
    orthogonalized out. No full dense left-null basis is needed.
    """
    B,J,volume,raw = (np.asarray(x,float) for x in (B,J,volume,raw))
    if B.ndim!=2 or J.ndim!=2 or B.shape[0]!=J.shape[0]:
        raise ValueError("invalid joint tangent matrix")
    nr,nv=B.shape
    nw=J.shape[1]
    if (min(nr,nv,nw)<1 or max(nr*(nv+nw),nw*nw)>LIMIT
            or volume.shape!=(nw,) or raw.shape!=(nw,)
            or not all(np.isfinite(x).all() for x in (B,J,volume,raw))
            or not np.isfinite([length_scale_m,velocity_scale_m_s]).all()
            or min(length_scale_m,velocity_scale_m_s)<=0):
        raise ValueError("invalid joint tangent operands")
    A=B*velocity_scale_m_s
    G=J*length_scale_m
    scale=np.hypot(np.linalg.norm(A,axis=1),np.linalg.norm(G,axis=1))
    if not np.isfinite(scale).all():
        raise ValueError("nonfinite joint row scales")
    active=scale>0
    A=A[active]/scale[active,None]
    G=G[active]/scale[active,None]
    if len(A):
        U,s,Vh=np.linalg.svd(A,full_matrices=False)
        cutoff=1e-11*max(1.,float(s[0]))
        velocity_interval=_rank_interval(s,cutoff)
        if velocity_interval["ambiguous_singular_values"]:
            # A questionable velocity range must never be eliminated as
            # though it were known. Preserve spectrum and fail closed.
            return {"state":"AMBIGUOUS_VELOCITY_RANK",
                    "velocity_rank":None,"wall_constraint_rank":None,
                    "wall_nullity":None,"wall_coordinates":nw,
                    "velocity_singular_values":s.tolist(),
                    "velocity_rank_interval":velocity_interval,
                    "finite_candidate_qualified":False},None
        rank=velocity_interval["rank_upper"]
        Ur=U[:,:rank]
        obstruction=G-Ur@(Ur.T@G)
    else:
        s=np.empty(0)
        rank=0
        velocity_interval={"cutoff":0.,"rank_lower":0,"rank_upper":0,
                           "ambiguous_singular_values":[]}
        obstruction=G
    blocks=[obstruction]
    vn=float(np.linalg.norm(volume))
    if vn:
        blocks.append(volume[None,:]/vn)
    if exclude is not None:
        x=np.asarray(exclude,float)
        if x.ndim!=2 or x.shape[1]!=nw or x.size>LIMIT or not np.isfinite(x).all():
            raise ValueError("invalid excluded wall directions")
        norm=np.linalg.norm(x,axis=1)
        blocks.append(x[norm>0]/norm[norm>0,None])
    R=np.vstack(blocks)
    if R.size>LIMIT:
        raise ValueError("joint wall constraint budget exceeded")
    projected,t,wall_interval=_wall_seed_projection(R,raw)
    r=wall_interval["rank_upper"]
    ambiguous=bool(wall_interval["ambiguous_singular_values"])
    raw_norm=float(np.linalg.norm(raw))
    retained=float(np.linalg.norm(projected))
    if not np.isfinite([raw_norm,retained]).all() or raw_norm==0:
        raise ValueError("empty joint wall seed")
    report={"velocity_rank":rank,
            "velocity_rank_interval":velocity_interval,
            "wall_constraint_rank":None if ambiguous else r,
            "wall_nullity":None if ambiguous else nw-r,
            "wall_rank_interval":wall_interval,
            "conservative_wall_rank":r,"conservative_wall_nullity":nw-r,
            "wall_rank_resolved":not ambiguous,
            "ambiguous_wall_modes_excluded":ambiguous,
            "wall_coordinates":nw,"velocity_singular_values":s.tolist(),
            "wall_singular_values":t.tolist(),
            "retained_seed_fraction":retained/raw_norm}
    if retained<=1e-8*raw_norm:
        return {**report,"state":"NO_USABLE_WALL_TANGENT",
                "finite_candidate_qualified":False},None
    wall=projected/retained
    if rank:
        dv=-Vh[:rank].T@((Ur.T@(G@wall))/s[:rank])
    else:
        dv=np.zeros(nv)
    residual=float(np.linalg.norm(A@dv+G@wall))
    budget=1e-9*max(1.,float(np.linalg.norm(G@wall)))
    wall_residual=float(np.linalg.norm(R@wall))
    if (not np.isfinite([residual,wall_residual]).all()
            or residual>budget or wall_residual>1e-9*max(1.,np.sqrt(nw))):
        raise ValueError("joint tangent fails independent linear residual")
    return {**report,"state":"CONSERVATIVE_LINEAR_TANGENT_COMPUTED" if ambiguous
                              else "LINEAR_TANGENT_COMPUTED",
            "linear_constraint_residual":residual,"linear_constraint_budget":budget,
            "wall_constraint_residual":wall_residual,
            "first_volume_variation_m2":float(volume@wall),
            "velocity_direction_l2":float(np.linalg.norm(dv)),
            "finite_candidate_qualified":False},(wall,dv*velocity_scale_m_s/length_scale_m)


def chart_tangent(chart,physical,solid_d,extension,raw):
    B,J,V=geometry_jacobian(chart,physical,solid_d,extension)
    v,_=accepted_coordinates(chart,physical,solid_d)
    points=chart.coordinates(physical,solid_d)[0][sorted(chart.fluid_ids)]
    length=float(np.linalg.norm(np.ptp(points,axis=0)))
    speed=max(float(np.max(np.abs(v))),1e-12)
    translations=np.array([[float(chart.geometry_keys[i][2]==c)
                            for i in extension.wall] for c in (1,2)])
    return select_tangent(B,J,V,raw,length_scale_m=length,velocity_scale_m_s=speed,
                          exclude=translations)
