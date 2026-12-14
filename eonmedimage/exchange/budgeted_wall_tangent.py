"""Velocity-budgeted wall seed selection in the reviewed joint tangent.

The filter guarantees a bounded linear response in a conservative subspace,
not global optimality or finite nonlinear feasibility.
"""
import numpy as np

LIMIT=8_000_000


def _interval(s,cutoff):
    return {"cutoff":float(cutoff),
            "rank_lower":int(np.count_nonzero(s>10*cutoff)),
            "rank_upper":int(np.count_nonzero(s>=cutoff/10)),
            "ambiguous_singular_values":s[(s>=cutoff/10)&(s<=10*cutoff)].tolist()}


def _right_basis(A):
    # Complete the right basis for a wide matrix, without forming a large
    # square left basis for a tall matrix.
    return np.linalg.svd(A,full_matrices=A.shape[0]<A.shape[1])


def select_budgeted_tangent(B,J,volume,raw,*,length_scale_m,velocity_scale_m_s,
                            velocity_rate_budget_s_inv,exclude=None,shape_map=None):
    """Nearest unit seed in a spectrally filtered conservative wall subspace.

    First eliminate the resolved velocity range, then keep only directions
    whose minimum Euclidean velocity response fits 80% of the given budget.
    Optionally remove modes without appreciable centered fluid displacement.
    """
    B,J,V,raw=(np.asarray(x,float) for x in (B,J,volume,raw))
    if B.ndim!=2 or J.ndim!=2 or B.shape[0]!=J.shape[0]:
        raise ValueError("invalid joint tangent matrices")
    nr,nv=B.shape
    nw=J.shape[1]
    L,U,limit=length_scale_m,velocity_scale_m_s,velocity_rate_budget_s_inv
    if (min(nr,nv,nw)<1 or max(nr*(nv+nw),nw*nw,nv*nw)>LIMIT
            or V.shape!=(nw,) or raw.shape!=(nw,)
            or not all(np.isfinite(x).all() for x in (B,J,V,raw))
            or not np.isfinite([L,U,limit]).all() or min(L,U,limit)<=0):
        raise ValueError("invalid bounded tangent operands")
    rn=float(np.linalg.norm(raw))
    if not np.isfinite(rn) or rn<=0:
        raise ValueError("empty wall seed")
    A,G=B*U,J*L
    scales=np.hypot(np.linalg.norm(A,axis=1),np.linalg.norm(G,axis=1))
    if not np.isfinite(scales).all():
        raise ValueError("nonfinite constraint scales")
    active=scales>0
    A,G=A[active]/scales[active,None],G[active]/scales[active,None]
    report={"velocity_rate_budget_s_inv":float(limit),
            "spectral_rate_limit_s_inv":float(.8*limit),
            "finite_candidate_qualified":False}
    if len(A):
        u,sv,vh=np.linalg.svd(A,full_matrices=False)
        interval=_interval(sv,1e-11*max(1.,float(sv[0])))
        report["velocity_rank_interval"]=interval
        if interval["ambiguous_singular_values"]:
            return {**report,"state":"AMBIGUOUS_VELOCITY_RANK"},None
        r=interval["rank_upper"]
        Ur=u[:,:r]
        O=G-Ur@(Ur.T@G)
        # Keep the velocity singular values distinct from subsequent wall,
        # response and shape spectra; the closure is evaluated again later.
        def response(H):
            return -vh[:r].T@((Ur.T@H)/sv[:r,None]) if r else np.zeros((nv,H.shape[1]))
    else:
        O=G
        report["velocity_rank_interval"]={"rank_lower":0,"rank_upper":0,
                                         "cutoff":0.,"ambiguous_singular_values":[]}
        def response(H):
            return np.zeros((nv,H.shape[1]))
    rows=[O]
    vn=float(np.linalg.norm(V))
    if vn:
        rows.append(V[None,:]/vn)
    if exclude is not None:
        X=np.asarray(exclude,float)
        if X.ndim!=2 or X.shape[1]!=nw or X.size>LIMIT or not np.isfinite(X).all():
            raise ValueError("invalid excluded wall directions")
        norms=np.linalg.norm(X,axis=1)
        rows.append(X[norms>0]/norms[norms>0,None])
    R=np.vstack(rows)
    if R.size>LIMIT:
        raise ValueError("wall constraint budget exceeded")
    if len(R):
        _,t,W=_right_basis(R)
        interval=_interval(t,1e-10*max(1.,float(t[0])))
        Z=W[interval["rank_upper"]:].T
    else:
        Z=np.eye(nw)
        interval={"rank_lower":0,"rank_upper":0,"cutoff":0.,"ambiguous_singular_values":[]}
    report.update(wall_rank_interval=interval,conservative_wall_nullity=Z.shape[1])
    if not Z.shape[1]:
        return {**report,"state":"NO_CONSERVATIVE_WALL_SUBSPACE"},None
    T=response(G@Z)*(U/L)
    if not np.isfinite(T).all():
        raise ValueError("nonfinite velocity response operator")
    _,s,W=_right_basis(T)
    rates=np.pad(s,(0,Z.shape[1]-len(s)))
    C=Z@W[rates<=.8*limit].T
    report.update(response_singular_values_s_inv=s.tolist(),low_speed_dimension=C.shape[1])
    if not C.shape[1]:
        return {**report,"state":"NO_LOW_SPEED_SUBSPACE"},None
    H=None
    if shape_map is not None:
        H=np.asarray(shape_map,float)
        if (H.ndim!=2 or not len(H) or H.shape[1]!=nw
                or H.size>LIMIT or not np.isfinite(H).all()):
            raise ValueError("invalid centered fluid shape map")
        _,s,W=np.linalg.svd(H@C,full_matrices=False)
        C=C@W[s>max(1e-8,64*np.finfo(float).eps*float(s[0]))].T
    report["shape_screened_dimension"]=C.shape[1]
    coeff=C.T@(raw/rn)
    retained=float(np.linalg.norm(coeff))
    report["retained_seed_fraction"]=retained
    if retained<=1e-3:
        return {**report,"state":"NO_SEED_ALIGNED_LOW_SPEED_DIRECTION"},None
    wall=C@(coeff/retained)
    wall/=np.linalg.norm(wall)
    # Recompute velocity from the selected direction, not a cancellation
    # of large response vectors in the spectral filter.
    scaled=response((G@wall)[:,None])[:,0]
    dv=scaled*(U/L)
    error=float(np.linalg.norm(A@scaled+G@wall))
    bound=1e-9*max(1.,float(np.linalg.norm(G@wall)))
    rr=float(np.linalg.norm(R@wall))
    rate=float(np.linalg.norm(dv))
    shape=None if H is None else float(np.linalg.norm(H@wall))
    report.update(linear_constraint_residual=error,linear_constraint_budget=bound,
                  wall_constraint_residual=rr,velocity_rate_s_inv=rate,
                  centered_fluid_shape_norm=shape,
                  first_volume_variation_m2=float(V@wall))
    if (not np.isfinite([error,rr,rate]).all() or error>bound or rr>1e-10
            or rate>limit or (shape is not None and (not np.isfinite(shape) or shape<=1e-8))):
        return {**report,"state":"REJECTED_INDEPENDENT_LINEAR_GATE"},None
    return {**report,"state":"BUDGETED_LINEAR_TANGENT_COMPUTED"},(wall,dv)


def chart_budgeted_tangent(chart,physical,solid_d,extension,raw,amplitude_m):
    from .ale_kinematic_projection import accepted_coordinates
    from .joint_kinematic_tangent import geometry_jacobian
    B,J,V=geometry_jacobian(chart,physical,solid_d,extension)
    v,_=accepted_coordinates(chart,physical,solid_d)
    ids=sorted(chart.fluid_ids)
    points=chart.coordinates(physical,solid_d)[0][ids]
    length=float(np.linalg.norm(np.ptp(points,axis=0)))
    speed=max(float(np.linalg.norm(v)),1e-12)
    eps=float(amplitude_m)
    if not np.isfinite([eps,length,speed]).all() or eps<=0 or length<=0:
        raise ValueError("invalid physical predictor amplitude")
    if eps>.1*length or 3*eps*speed/length>.25*speed:
        return {"state":"AMPLITUDE_EXCEEDS_EXISTING_BUDGET",
                "finite_candidate_qualified":False},None
    # Match the merged nonlinear corrector's original 3*uscale <= 0.25*speed.
    limit=speed/(12*eps)
    translations=np.array([[float(chart.geometry_keys[i][2]==c)
                            for i in extension.wall] for c in (1,2)])
    idx=chart.md[ids].ravel()
    nw=len(extension.wall)
    if len(idx)*nw>LIMIT:
        raise ValueError("fluid shape map exceeds budget")
    H=np.zeros((len(idx),nw))
    H[idx>=0]=extension.E[idx[idx>=0]]
    H=H.reshape(len(ids),3,nw)
    H=(H-H.mean(axis=0)).reshape(-1,nw)
    return select_budgeted_tangent(B,J,V,raw,length_scale_m=length,
                                   velocity_scale_m_s=max(float(np.max(np.abs(v))),1e-12),
                                   velocity_rate_budget_s_inv=limit,
                                   exclude=translations,shape_map=H)
