"""Anchored automatic phase unwrapping for coherent PC-MRI research data.

The local Itoh condition (true edge increment < pi) is an assumption.
Reject inconsistent graph cycles and missing component anchors; no arbitrary
global alias offset, silent correction, or vendor encoding inference.
"""
from collections import deque
import numpy as np
from .flow import background_phase,integrate_pcmri


def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi


def unwrap_anchored(phase,mask,anchors,*,max_edge_rad=2.8,cycle_tol=1e-6,max_samples=2_000_000):
    p=np.asarray(phase,float); m=np.asarray(mask)
    if p.ndim not in (2,3) or p.shape!=m.shape or m.dtype.kind!='b' or not m.any() or p.size>max_samples or not np.isfinite(p).all() or np.any(np.abs(p)>np.pi+1e-7):
        raise ValueError('finite wrapped phase and matching nonempty 2D or t-u-v mask required')
    if not np.isfinite(max_edge_rad) or not 0<max_edge_rad<np.pi or not np.isfinite(cycle_tol) or not 0<cycle_tol<.01:
        raise ValueError('invalid unwrapping tolerances')
    if not anchors: raise ValueError('explicit phase anchor required for each connected component')
    out=np.full(p.shape,np.nan); visited=np.zeros(p.shape,bool)
    for key,value in anchors.items():
        k=tuple(key)
        if len(k)!=p.ndim or any(type(x)!=int or not 0<=x<n for x,n in zip(k,p.shape)) or not m[k] or not np.isfinite(value) or abs(wrap(value-p[k]))>cycle_tol:
            raise ValueError('invalid or incompatible anchor')
        if visited[k]:
            if abs(out[k]-value)>cycle_tol: raise ValueError('conflicting anchors')
            continue
        queue=deque([k]); out[k]=value; visited[k]=True
        while queue:
            k=queue.popleft()
            for axis,n in enumerate(p.shape):
                for step in (-1,1):
                    neighbor=list(k); neighbor[axis]+=step
                    if not 0<=neighbor[axis]<n: continue
                    j=tuple(neighbor)
                    if not m[j]: continue
                    delta=float(wrap(p[j]-p[k]))
                    if abs(delta)>max_edge_rad: raise ValueError('phase edge exceeds coherence limit')
                    proposed=out[k]+delta
                    if visited[j]:
                        if abs(out[j]-proposed)>cycle_tol: raise ValueError('inconsistent phase cycle; residue detected')
                    else:
                        out[j]=proposed; visited[j]=True; queue.append(j)
    if np.any(m&~visited): raise ValueError('unanchored connected phase component')
    return np.where(m,out,0.)


def corrected_pcmri(phase,mask,stationary,anchors,venc_m_s,spacing_mm,**options):
    """Circular background estimate per time frame, then anchored unwrapping.

    Anchors are known background-corrected unwrapped phases. Out-of-mask
    velocities are zero; no clinically validated automatic ambiguity resolution.
    """
    p=np.asarray(phase,float); m=np.asarray(mask); s=np.asarray(stationary)
    if p.ndim!=3 or not np.isfinite(p).all() or np.any(np.abs(p)>np.pi+1e-7) or m.dtype.kind!='b' or s.dtype.kind!='b' or m.shape not in (p.shape,p.shape[1:]) or s.shape not in (p.shape,p.shape[1:]) or not np.isfinite(venc_m_s) or venc_m_s<=0:
        raise ValueError('valid PC-MRI phase stack, masks and positive VENC required')
    m=np.broadcast_to(m,p.shape); s=np.broadcast_to(s,p.shape)
    if np.any(m&s): raise ValueError('stationary reference must not overlap flow mask')
    bg=np.array([background_phase(a,b) for a,b in zip(p,s)])
    u=unwrap_anchored(wrap(p-bg[:,None,None]),m,anchors,**options)*venc_m_s/np.pi
    return u,integrate_pcmri(u,m,spacing_mm),bg
