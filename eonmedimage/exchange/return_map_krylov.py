"""Bounded real matrix-free Arnoldi and paired return-map diagnostics.

No native solver dependency. A user-supplied action must represent one
fixed scaled state space and one fixed return-map derivative. Numerical
Ritz residuals do not certify unobserved eigenvalues or native stability.
"""
import math
from dataclasses import dataclass

import numpy as np

MAX_BASIS=128
MAX_VECTOR_ELEMENTS=8_000_000


def _vector(value,n=None):
    a=np.asarray(value)
    if (a.ndim!=1 or not len(a) or np.iscomplexobj(a) or a.dtype.kind not in "fiu"
            or (n is not None and a.shape!=(n,)) or not np.isfinite(a).all()):
        raise ValueError("finite real state vector with fixed dimension required")
    return np.asarray(a,dtype=float)


def _positive(x,name,zero=False):
    if isinstance(x,(bool,np.bool_)) or not math.isfinite(x) or x<0 or (x==0 and not zero):
        raise ValueError("invalid "+name)
    return float(x)


def _norm(x):
    # Scaling avoids squaring small/large physical quantities before normalization.
    a=np.asarray(x)
    scale=float(np.max(np.abs(a))) if a.size else 0.
    if scale==0:return 0.
    value=scale*float(np.linalg.norm(a/scale))
    if not math.isfinite(value):raise ValueError("nonfinite vector norm")
    return value


@dataclass(frozen=True)
class PairedAction:
    direction: np.ndarray
    full: np.ndarray
    half: np.ndarray
    disagreement_l2: float
    relative_disagreement: float|None
    even_full_l2: float
    even_half_l2: float


def paired_action(direction,epsilon,base,plus,minus,plus_half,minus_half,scales):
    """Two-amplitude central differences in explicit dimensionless coordinates.

    Inputs are full observed vectors in physical units, except direction,
    which belongs to the scaled coordinates. The caller must independently
    establish actual signed initial perturbations and native source identity.
    The disagreement is empirical, not a rigorous derivative-error bound.
    """
    v=_vector(direction);n=len(v);s=_vector(scales,n)
    eps=_positive(epsilon,"perturbation amplitude")
    if np.any(s<=0) or not math.isclose(_norm(v),1.,rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError("positive state scales and unit direction required")
    b,p,m,ph,mh=[_vector(x,n) for x in (base,plus,minus,plus_half,minus_half)]
    full=((p-m)/s)/(2*eps)
    half=((ph-mh)/s)/eps
    ef=((p-b)+(m-b))/s
    eh=((ph-b)+(mh-b))/s
    if not all(np.isfinite(x).all() for x in (full,half,ef,eh)):
        raise ValueError("nonfinite paired action")
    err=_norm(full-half);size=max(_norm(full),_norm(half))
    return PairedAction(v.copy(),full,half,err,err/size if size else None,_norm(ef),_norm(eh))


def centered_action(propagate,base_initial,direction,scales,epsilon):
    """Execute four independent map evaluations and an unperturbed evaluation.

    This utility does not implement native checkpoint mutation, admissibility,
    or any particular PDE. Propagate must be a deterministic, isolated callback.
    The initial vector is physical; direction is in scaled coordinates.
    """
    x=_vector(base_initial);v=_vector(direction,len(x));s=_vector(scales,len(x))
    eps=_positive(epsilon,"perturbation amplitude")
    if np.any(s<=0) or not math.isclose(_norm(v),1.,rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError("positive state scales and unit direction required")
    dx=eps*s*v
    candidates=[x,x+dx,x-dx,x+dx/2,x-dx/2]
    # A perturbation lost to rounding is not an admissible FD experiment.
    active=dx!=0
    if not active.any() or any(np.any(z[active]==x[active]) for z in candidates[1:]):
        raise ValueError("perturbation below representable state resolution")
    outputs=[_vector(propagate(z.copy()),len(x)) for z in candidates]
    return paired_action(v,eps,*outputs,s)


def _as_pair(action,v):
    result=action(v.copy())
    if isinstance(result,PairedAction):
        if not np.array_equal(result.direction,v):
            raise ValueError("paired action direction identity mismatch")
        a=_vector(result.full,len(v));b=_vector(result.half,len(v))
        err=_norm(a-b)
        size=max(_norm(a),_norm(b))
        if not math.isclose(err,result.disagreement_l2,rel_tol=1e-12,abs_tol=1e-15):
            raise ValueError("paired disagreement differs from raw action")
        return b,err,(err/size if size else None)
    return _vector(result,len(v)),None,None


def arnoldi(action,initial,*,basis_size,max_actions,ritz_count,
            residual_rtol,residual_atol=0.,breakdown_rtol=1e-13,
            paired_rtol=None,paired_atol=0.):
    """Twice-MGS real Krylov basis, complex Ritz pairs and fresh residual tests.

    Each action call receives a real unit vector. Independent residuals are
    recomputed with real and imaginary parts; no full dense operator forms.
    The call budget includes these fresh actions. A callback can return a
    PairedAction to monitor amplitude disagreement, with explicitly reviewed
    tolerances. The empirical bound is not a proof of FD convergence.
    """
    x=_vector(initial);n=len(x)
    if (type(basis_size) is not int or not 1<=basis_size<=min(MAX_BASIS,n)
        or n*(basis_size+1)>MAX_VECTOR_ELEMENTS
        or type(ritz_count) is not int or not 1<=ritz_count<=basis_size
        or type(max_actions) is not int or not basis_size<=max_actions<=basis_size+2*ritz_count):
        raise ValueError("invalid bounded Arnoldi dimensions or action budget")
    rt=_positive(residual_rtol,"Ritz residual relative tolerance",True)
    at=_positive(residual_atol,"Ritz residual absolute tolerance",True)
    bt=_positive(breakdown_rtol,"breakdown tolerance")
    if rt==at==0:raise ValueError("explicit nonzero residual tolerance required")
    if paired_rtol is not None:
        prt=_positive(paired_rtol,"paired relative tolerance",True)
        pat=_positive(paired_atol,"paired absolute tolerance",True)
        if prt==pat==0:raise ValueError("explicit nonzero paired tolerance required")
    else:prt=pat=None
    qnorm=_norm(x)
    if qnorm==0:raise ValueError("nonzero initial Krylov direction required")
    Q=np.zeros((n,basis_size+1));H=np.zeros((basis_size+1,basis_size))
    Q[:,0]=x/qnorm
    logs=[];inexact=False
    def call(v,stage):
        nonlocal inexact
        if len(logs)>=max_actions:raise RuntimeError("matrix-free action budget exhausted")
        a,err,rel=_as_pair(action,v)
        size=_norm(a)
        if err is not None:inexact=True
        accepted=(err is not None and err<=pat+prt*size) if prt is not None else None
        logs.append({"stage":stage,"action_norm":size,"paired_disagreement_l2":err,
                     "paired_relative_disagreement":rel,"paired_gate_passed":accepted})
        return a
    k=0;stop="BASIS_LIMIT"
    for j in range(basis_size):
        a=call(Q[:,j],f"krylov-{j+1}")
        w=a.copy()
        # Twice modified Gram-Schmidt, never assume a symmetric operator.
        for _ in range(2):
            for i in range(j+1):
                h=float(Q[:,i]@w);H[i,j]+=h;w-=h*Q[:,i]
        beta=_norm(w);H[j+1,j]=beta;k=j+1
        if beta<=bt*max(_norm(a),_norm(H[:j+1,j]),np.finfo(float).tiny):
            stop="NUMERICAL_BREAKDOWN";break
        Q[:,j+1]=w/beta
    B=Q[:,:k];hk=H[:k,:k]
    lam,z=np.linalg.eig(hk)
    order=sorted(range(k),key=lambda i:(-abs(lam[i]),-lam[i].real,-lam[i].imag,i))
    pairs=[]
    for i in order[:min(ritz_count,k)]:
        eig=complex(lam[i]);y=z[:,i];v=B@y;vn=_norm(v)
        if vn==0:raise ValueError("empty Ritz vector")
        v=v/vn;y=y/vn
        predicted=abs(H[k,k-1]*y[-1])
        # Fresh calls require one or two real vectors, not complex native states.
        parts=[(v.real,1.),(v.imag,1j)]
        needed=sum(_norm(p)>0 for p,_ in parts)
        row={"real":eig.real,"imag":eig.imag,"modulus":abs(eig),
             "projected_residual_estimate":float(predicted),"fresh_residual_l2":None,
             "fresh_residual_limit":None,"residual_passed":None,"paired_gate_passed":None}
        if len(logs)+needed<=max_actions:
            start=len(logs);av=np.zeros(n,complex)
            for part,coefficient in parts:
                size=_norm(part)
                if size>0:av+=coefficient*size*call(part/size,"ritz-direct")
            residual=_norm(av-eig*v)
            limit=at+rt*max(_norm(av),abs(eig))
            gates=[r["paired_gate_passed"] for r in logs[start:]]
            row.update(fresh_residual_l2=residual,fresh_residual_limit=limit,
                       residual_passed=bool(residual<=limit),
                       paired_gate_passed=all(g is True for g in gates) if prt is not None else None)
        pairs.append(row)
    orthogonality=_norm((B.T@B-np.eye(k)).ravel())
    # A partial Krylov subspace cannot exclude modes outside the explored span.
    complete=k==n and stop=="NUMERICAL_BREAKDOWN"
    all_pair_checks=all(r["residual_passed"] is True for r in pairs)
    paired_ok=all(r["paired_gate_passed"] is True for r in logs) if prt is not None else None
    return {"schema":"eonmedimage.matrix-free-arnoldi-diagnostic","version":1,
            "state_dimension":n,"basis_dimension":k,"stop_reason":stop,
            "basis_orthogonality_frobenius":orthogonality,"action_calls":len(logs),
            "action_budget":max_actions,"ritz_pairs":pairs,"actions":logs,
            "full_dimension_explored":complete,"requested_ritz_residuals_passed":all_pair_checks,
            "paired_gate_passed":paired_ok,"paired_actions_observed":inexact,
            "full_native_floquet_qualified":False,
            "scope":"bounded numerical Krylov diagnostics for supplied action; native orbit, admissible complete-state derivative and unobserved modes are not certified"}
