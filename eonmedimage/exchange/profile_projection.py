"""Qualified approximation of a measured P1 field by an EONSim scalar profile.

This is NOT arbitrary nodal input. Reject a measured spatial field when the
native separable velocity law cannot represent it within explicit tolerances.
"""
import json
from pathlib import Path
import numpy as np
from ..hemodynamics.boundary_map import patch_weights,native_waveform
from .bundle import digest
from .fsi_workflow import check_flow_inlet


def project_profile(points,triangles,times_s,velocity,*,period_s,profile,
                    max_relative_l2,max_abs_error_m_s,velocity_floor_m_s):
    p=np.asarray(points,float); t=np.asarray(times_s,float); u=np.asarray(velocity,float)
    w,m=patch_weights(p,triangles)
    if u.shape!=(len(t),len(p),3) or not np.isfinite(u).all() or not np.isfinite([max_relative_l2,max_abs_error_m_s,velocity_floor_m_s]).all() or not 0<max_relative_l2<1 or max_abs_error_m_s<=0 or velocity_floor_m_s<=0:
        raise ValueError('reviewed profile error gates and finite nodal field required')
    q=np.einsum('tij,ij->t',u,w)
    native=native_waveform(t,q,period_s,profile)
    if profile.get('profile','rectangle')=='rectangle':
        ax=profile['axis']; lo=np.asarray(profile['lower'],float); hi=np.asarray(profile['upper'],float)
        if type(ax)!=int or ax not in (0,1,2) or lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite([lo,hi]).all() or lo[ax]!=hi[ax] or np.any(np.delete(hi-lo,ax)<=0) or np.any(p<lo-1e-12) or np.any(p>hi+1e-12):
            raise ValueError('invalid reviewed rectangular profile bounds')
        axes=[j for j in range(3) if j!=ax]; r=np.clip((p[:,axes]-lo[axes])/(hi[axes]-lo[axes]),0,1)
        shape=np.prod(r*(1-r),axis=1); inward=np.eye(3)[ax]
    else:
        center=np.asarray(profile['center'],float); radius=float(profile['radius'])
        if 'axis' in profile:
            ax=profile['axis']
            if type(ax)!=int or ax not in (0,1,2): raise ValueError('invalid circle axis')
            inward=np.eye(3)[ax]
        else: inward=np.asarray(profile['direction'],float)
        if inward.shape!=(3,) or not np.isfinite(inward).all() or np.linalg.norm(inward)<=0 or center.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius<=0:
            raise ValueError('invalid circle')
        inward=inward/np.linalg.norm(inward)
        d=p-center; axial=d@inward; rr=np.sum((d-axial[:,None]*inward)**2,axis=1)/radius**2
        if np.any(abs(axial)>1e-12) or np.any(rr>1+1e-12): raise ValueError('profile outside reviewed circle')
        shape=np.maximum(0,1-rr)
    a,b,c=p[np.asarray(triangles)].transpose(1,0,2); area_vectors=np.cross(b-a,c-a)/2
    if np.any(abs(area_vectors@inward/np.linalg.norm(area_vectors,axis=1)+1)>1e-10):
        raise ValueError('native inward direction must oppose outward face normal')
    basis=shape[:,None]*inward
    flux=-float(np.sum(basis*w))
    if not np.isfinite(flux) or flux<=0: raise ValueError('zero native discrete profile flux')
    v=-q[:,None,None]/flux*basis
    delta=v-u
    e=np.sqrt(np.sum(m[None,:,None]*delta**2,axis=(1,2))/m.sum())
    scale=np.maximum(velocity_floor_m_s,np.sqrt(np.sum(m[None,:,None]*u**2,axis=(1,2))/m.sum()))
    relative=float(np.max(e/scale)); maximum=float(np.max(np.linalg.norm(delta,axis=2)))
    actual=np.einsum('tij,ij->t',v,w)
    if not np.allclose(actual,q,rtol=1e-10,atol=1e-14): raise ValueError('projected native flux differs')
    if relative>max_relative_l2 or maximum>max_abs_error_m_s:
        raise ValueError(f'measured profile not representable within reviewed limits (L2={relative:g}, max={maximum:g} m/s)')
    return {'inlet':{'tag':1,'flow_rate':native},'max_relative_lumped_l2':relative,
            'max_abs_error_m_s':maximum,'max_flux_error_m3_s':float(np.max(abs(actual-q))),
            'scope':'qualified native separable profile approximation, not arbitrary nodal velocity'}


def prepare_profile(meshdir,mapped_npz,spec):
    from eonmesh.bundle import check
    import meshio
    root=Path(meshdir);check(root)
    if set(spec)!={'reviewed','period_s','profile','max_relative_l2','max_abs_error_m_s','velocity_floor_m_s'} or spec['reviewed'] is not True:
        raise ValueError('explicit reviewed native profile approximation required')
    with np.load(mapped_npz,allow_pickle=False) as f:
        meta=json.loads(f['metadata_json'].item())
        if meta.get('schema')!='eonmedimage.p1-boundary-velocity' or meta.get('version')!=1 or meta.get('tag')!=1 or meta.get('mesh_sha256')!=digest(root/'fluid.msh') or meta.get('coordinate_system')!='LPS' or meta.get('units')!='SI':
            raise ValueError('mapped field does not bind this verified mesh inlet')
        m=meshio.read(root/'fluid.msh'); faces=m.get_cells_type('triangle'); tags=m.get_cell_data('gmsh:physical','triangle')
        nodes,local=np.unique(faces[tags==1].ravel(),return_inverse=True); local=local.reshape(-1,3)
        if not np.array_equal(f['node_ids_1based'],nodes+1) or not np.array_equal(f['triangles'],local) or not np.array_equal(f['points_m'],m.points[nodes]):
            raise ValueError('mapped patch identity mismatch')
        u=f['velocity_m_s']; t=f['times_s']
        result=project_profile(m.points[nodes],local,t,u,**{k:v for k,v in spec.items() if k!='reviewed'})
    result['native_preflight']=check_flow_inlet(root,result['inlet'])
    result['mapped_field_sha256']=digest(mapped_npz);result['mesh_sha256']=meta['mesh_sha256'];result['reviewed_spec']=spec
    return result
