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
                  'case_sha256':digest(stage/'case.yaml'),'mesh_manifest_sha256':digest(meshdir/'manifest.json'),
                  'scope':'explicit research handoff; no clinical validation'})
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root
