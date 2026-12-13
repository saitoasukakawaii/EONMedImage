"""Flux-constrained P1 nodal mapping from calibrated MRI to CFD patch."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates


def patch_weights(points,faces):
    p=np.asarray(points,float); f=np.asarray(faces)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all() or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or not len(f) or f.min()<0 or f.max()>=len(p) or len(np.unique(f))!=len(p):
        raise ValueError('finite compact oriented patch required')
    if len(np.unique(np.sort(f,axis=1),axis=0))!=len(f): raise ValueError('duplicate patch triangle')
    a,b,c=p[f].transpose(1,0,2); vectors=np.cross(b-a,c-a)/2; area=np.linalg.norm(vectors,axis=1)
    if np.any(area<=0): raise ValueError('degenerate patch triangle')
    weights=np.zeros_like(p); mass=np.zeros(len(p))
    for col in f.T:
        np.add.at(weights,col,vectors/3); np.add.at(mass,col,area/3)
    return weights,mass


def map_patch(series,points_m,faces,*,fixed_nodes=(),target_outward_m3_s=None,max_correction_m_s=.2):
    """Interpolate velocity and enforce the exact discrete P1 oriented flux.

    Preserve fixed no-slip/interface nodes. The minimal lumped L2 correction
    solves one scalar flux constraint per phase; it is not a full
    divergence-free volumetric projection. Geometry in metres, MRI LPS/mm.
    """
    p=np.asarray(points_m,float); w,mass=patch_weights(p,faces)
    fixed=np.asarray(fixed_nodes,dtype=np.int64)
    if fixed.ndim!=1 or (fixed.size and (fixed.min()<0 or fixed.max()>=len(p))): raise ValueError('invalid fixed nodes')
    free=np.ones(len(p),bool); free[fixed]=False
    if not np.isfinite(max_correction_m_s) or max_correction_m_s<=0: raise ValueError('positive correction limit required')
    ij=series.spatial.index(p*1000)
    if np.any(ij<-1e-7) or np.any(ij>np.array(series.velocity.shape[1:4])-1+1e-7): raise ValueError('patch outside measured velocity field')
    ij=np.clip(ij,0,np.array(series.velocity.shape[1:4])-1)
    raw=np.stack([np.column_stack([map_coordinates(v[...,j],ij.T,order=1,mode='nearest') for j in range(3)]) for v in series.velocity])
    q0=np.einsum('tij,ij->t',raw,w)
    target=q0 if target_outward_m3_s is None else np.asarray(target_outward_m3_s,float)
    if target.shape!=q0.shape or not np.isfinite(target).all(): raise ValueError('one finite signed target flux per phase required')
    u=raw.copy(); u[:,fixed]=0
    q=np.einsum('tij,ij->t',u,w)
    denom=float(np.sum(w[free]**2/mass[free,None]))
    if denom<=0 or not np.isfinite(denom): raise ValueError('no free flux-carrying patch degree of freedom')
    u[:,free]+=(target-q)[:,None,None]/denom*w[free]/mass[free,None]
    correction=float(np.max(np.linalg.norm(u-raw,axis=-1)))
    if correction>max_correction_m_s: raise ValueError('velocity correction exceeds reviewed limit')
    actual=np.einsum('tij,ij->t',u,w)
    if not np.allclose(actual,target,rtol=1e-10,atol=1e-14): raise ValueError('discrete flux correction failed')
    return u,{'raw_outward_m3_s':q0.tolist(),'target_outward_m3_s':target.tolist(),
              'mapped_outward_m3_s':actual.tolist(),'max_flux_error_m3_s':float(max(abs(actual-target))),
              'max_correction_m_s':correction,'fixed_nodes':len(set(fixed.tolist())),
              'scope':'P1 patch flux; not a divergence-free volume projection'}


def export_patch(meshdir,tag,series,path,*,target_outward_m3_s=None,max_correction_m_s=.2,registration_receipt=None):
    from eonmesh.bundle import check
    from ..exchange.bundle import digest
    import json,io,meshio
    from contextlib import redirect_stdout
    root=Path(meshdir); check(root)
    with redirect_stdout(io.StringIO()): mesh=meshio.read(root/'fluid.msh')
    f=mesh.get_cells_type('triangle'); t=mesh.get_cell_data('gmsh:physical','triangle')
    if type(tag)!=int or tag in (3,) or not np.any(t==tag): raise ValueError('explicit fluid inlet/outlet patch required')
    nodes,local=np.unique(f[t==tag].ravel(),return_inverse=True)
    local=local.reshape(-1,3)
    fixed=np.flatnonzero(np.isin(nodes,np.unique(f[t==3])))
    values,report=map_patch(series,mesh.points[nodes],local,fixed_nodes=fixed,
                            target_outward_m3_s=target_outward_m3_s,max_correction_m_s=max_correction_m_s)
    report.update({'schema':'eonmedimage.p1-boundary-velocity','version':1,'tag':tag,
                   'mesh_sha256':digest(root/'fluid.msh'),'coordinate_system':'LPS','units':'SI',
                   'native_solver_arbitrary_nodal_input_qualified':False})
    if registration_receipt is not None:
        if not isinstance(registration_receipt,dict): raise ValueError('registration receipt must be a dictionary')
        # Serialize before creating output; reject non-finite provenance.
        json.dumps(registration_receipt,allow_nan=False)
        report['registration_receipt']=registration_receipt
    with Path(path).open('xb') as out:
        np.savez_compressed(out,node_ids_1based=nodes+1,points_m=mesh.points[nodes],triangles=local,
                            times_s=series.times_s,velocity_m_s=values,metadata_json=np.array(json.dumps(report,allow_nan=False)))
    return report


def native_waveform(times_s,outward_m3_s,period_s,profile):
    """EONSim native signed inward scalar flux, not arbitrary nodal data."""
    from .flow import cycle_volume
    cycle_volume(times_s,outward_m3_s,period_s)
    if not isinstance(profile,dict) or set(profile)&{'samples','period','mean','amplitude'}:
        raise ValueError('reviewed geometric profile only')
    kind=profile.get('profile','rectangle')
    if kind=='rectangle':
        if not {'axis','lower','upper'}<=set(profile) or set(profile)-{'profile','axis','lower','upper'}: raise ValueError('explicit rectangular bounds')
    elif kind=='circle':
        if not {'center','radius'}<=set(profile) or ('axis' in profile)==('direction' in profile) or set(profile)-{'profile','center','radius','axis','direction'}: raise ValueError('explicit circular profile')
    else: raise ValueError('unknown native profile')
    return {**profile,'period':float(period_s),'samples':[[float(t),-float(q)] for t,q in zip(times_s,outward_m3_s)]}
