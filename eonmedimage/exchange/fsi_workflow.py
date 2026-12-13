"""Explicit reviewed anatomy-to-solver handoff, with hashes and staged publication.

No automatic selection of wall, tear, flow or constitutive law from CTA.
A successful preparation is not a solver run or a patient validation.
"""
import json
from pathlib import Path
import os
import shutil
import tempfile
import numpy as np
from .dissection import load_dissection
from .bundle import dump_json,digest
from ..vascular.tetmesh import tetrahedralize,export_tet_reference
from ..vascular.plc import smooth_joint,remesh_tetgen


def check_flow_inlet(meshdir,inlet):
    """Match EONSim's normalized rectangle/circle profile at interface rims.

    Reject a nonzero profile on shared nodes, out-of-plane coordinates,
    incorrect direction or zero discrete flux before writing the solver case.
    Does not replace the solver's own native preflight.
    """
    if 'flow_rate' not in inlet:
        return {'kind':'native_affine_check_pending'}
    import meshio
    from contextlib import redirect_stdout
    import io
    with redirect_stdout(io.StringIO()):
        m=meshio.read(Path(meshdir)/'fluid.msh')
    faces=m.get_cells_type('triangle')
    tags=m.get_cell_data('gmsh:physical','triangle')
    cap=faces[tags==1]; wall=faces[tags==3]
    if not len(cap) or not len(wall): raise ValueError('missing inlet or interface')
    ids=np.unique(cap); shared=np.intersect1d(ids,np.unique(wall))
    p=m.points[ids]; flow=inlet['flow_rate']
    if flow.get('profile','rectangle')=='rectangle':
        ax=flow['axis']; lo=np.asarray(flow['lower'],float); hi=np.asarray(flow['upper'],float)
        if type(ax)!=int or ax not in (0,1,2) or lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite([lo,hi]).all() or lo[ax]!=hi[ax] or np.any(np.delete(hi-lo,ax)<=0):
            raise ValueError('invalid rectangular inlet bounds')
        if np.any(p<lo-1e-12) or np.any(p>hi+1e-12):
            raise ValueError('inlet outside reviewed rectangular bounds')
        axes=[j for j in range(3) if j!=ax]
        r=np.clip((p[:,axes]-lo[axes])/(hi[axes]-lo[axes]),0,1)
        shape=np.prod(r*(1-r),axis=1)
        inward=np.eye(3)[ax]
    elif flow.get('profile')=='circle':
        center=np.asarray(flow['center'],float); radius=float(flow['radius'])
        if center.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius<=0:
            raise ValueError('invalid circular inlet')
        if 'direction' in flow:
            inward=np.asarray(flow['direction'],float)
        else:
            ax=flow['axis']
            if type(ax)!=int or ax not in (0,1,2): raise ValueError('invalid inlet axis')
            inward=np.eye(3)[ax]
        if inward.shape!=(3,) or not np.isfinite(inward).all() or np.linalg.norm(inward)==0:
            raise ValueError('invalid inward direction')
        inward=inward/np.linalg.norm(inward)
        d=p-center; axial=d@inward
        radial=d-axial[:,None]*inward
        rr=np.sum(radial**2,axis=1)/radius**2
        if np.any(abs(axial)>1e-12) or np.any(rr>1+1e-12): raise ValueError('inlet outside reviewed circle')
        shape=np.maximum(0,1-rr)
    else: raise ValueError('unknown inlet flow profile')
    by_node=np.zeros(len(m.points)); by_node[ids]=shape
    if np.any(abs(by_node[shared])>1e-12):
        raise ValueError('inlet flow conflicts with homogeneous/interface constraint: split ports or choose a compatible profile')
    a,b,c=m.points[cap].transpose(1,0,2)
    normal_area=np.cross(b-a,c-a)*.5; area=np.linalg.norm(normal_area,axis=1)
    if np.any(area<=0) or np.any(abs((normal_area@inward)/area+1)>1e-10):
        raise ValueError('inlet direction does not oppose outward face normal')
    flux=float(np.sum(area*np.mean(by_node[cap],axis=1)))
    if flux<=0 or not np.isfinite(flux): raise ValueError('zero discrete inlet profile flux')
    return {'kind':'flow_rate','inlet_nodes':len(ids),'interface_rim_nodes':len(shared),
            'unscaled_profile_integral_m2':flux,'max_interface_profile':float(max(by_node[shared],default=0.))}


def prepare_fsi(bundle,spec,destination):
    from eonmesh.bundle import build,check
    from eonmesh.topology import audit_bundle
    if not isinstance(spec,dict) or set(spec)-{'boundary_rules','smoothing','tetgen','max_voxels','physics','reviewed','mesher'}:
        raise ValueError('unknown FSI workflow specification')
    if spec.get('reviewed') is not True: raise ValueError('explicit reviewed anatomy and boundary intent required')
    physics=spec['physics']
    required={'dt','steps','density','viscosity','solid_density','young','poisson','pressure','inlet'}
    if not isinstance(physics,dict) or not required<=set(physics) or set(physics)-required-{'pressure_time','material','output_interval'}:
        raise ValueError('explicit physical parameters and inlet required; no automatic patient settings')
    for k in ('dt','density','viscosity','solid_density','young'):
        if type(physics[k]) not in (int,float) or not np.isfinite(physics[k]) or physics[k]<=0: raise ValueError('positive physical parameter '+k)
    if type(physics['steps'])!=int or physics['steps']<1 or not -1<physics['poisson']<.5 or not np.isfinite(physics['pressure']):
        raise ValueError('invalid time or material parameters')
    if physics['inlet'].get('tag')!=1: raise ValueError('explicit inlet tag 1 required')
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.eon-fsi-',dir=root.parent))
    try:
        anatomy=load_dissection(bundle)
        mesh=tetrahedralize(anatomy,max_voxels=spec.get('max_voxels',100000))
        smoothing={}
        if spec.get('smoothing') is not None:
            mesh,smoothing=smooth_joint(mesh,spec['boundary_rules'],**spec['smoothing'])
        method=spec.get('mesher','voxel')
        if method=='voxel':
            export_tet_reference(mesh,spec['boundary_rules'],stage/'mesh.npz'); remesh={}
        elif method=='tetgen':
            remesh=remesh_tetgen(mesh,spec['boundary_rules'],stage/'mesh.npz',**spec.get('tetgen',{}))
        else: raise ValueError('unknown mesher')
        recipe={'version':1,'units':'mm','geometry':{'type':'labelled_tet','path':'mesh.npz'},
                'quality':{'min_mean_ratio':.005}}
        dump_json(stage/'recipe.json',recipe)
        meshdir=stage/'mesh'; quality=build(stage/'recipe.json',meshdir)
        if check(meshdir)!=quality or not audit_bundle(meshdir)['strict_pass']: raise ValueError('downstream mesh verification failed')
        inlet_check=check_flow_inlet(meshdir,physics['inlet'])
        cfg=json.loads((meshdir/'eonsim.json').read_text(encoding='utf-8'))
        # Keep the verified EONMesh directory immutable; solver inputs use
        # relative paths from the outer case file, output a separate directory.
        cfg['mesh']='mesh/fluid.msh'; cfg['output']='results/fsi.vtu'
        cfg['fsi']['domains']['solid_mesh']='mesh/solid.msh'
        cfg['fsi'].update(physics)
        cfg['fsi']['output_interval']=physics.get('output_interval',1)
        cfg['solver']={'relative_tolerance':1e-8,'absolute_tolerance':1e-10,'maximum_iterations':30}
        dump_json(stage/'case.yaml',cfg)
        dump_json(stage/'qualification.json',{'state':'PREPARED_NOT_SOLVED','anatomy_manifest_sha256':digest(Path(bundle)/'manifest.json'),
                  'input_spec':spec,'smoothing':smoothing,'remesh':remesh,'mesh_quality':quality,
                  'inlet_check':inlet_check,'case_sha256':digest(stage/'case.yaml'),'mesh_manifest_sha256':digest(meshdir/'manifest.json'),
                  'scope':'explicit research handoff; no clinical validation'})
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root
