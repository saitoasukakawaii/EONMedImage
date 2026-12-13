"""Complete fixed-normal moving pressure caps for reviewed conforming FSI.

Use only the pinned external-window ABI. Preserve every original face, node,
tag, and solid mesh byte. Normal-only end supports are an explicit changed
mechanical boundary model, not a claim of equivalence or patient validation.
"""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
from .fixed_ports import _json,_load_source,_face_geometry,_one_patch,_case
from .bundle import digest,dump_json

UPSTREAM={'eonsim_base':'04eaf9c7c67f3779a50cffded95d22808c7bb5ac',
          'coupling_revision':'fb4419b0b3e56a053c5d061953e454108e3a92c3',
          'scope':'fixed Cartesian normal, tangential ALE deformation, BE external windows'}


def plane_port(points,faces,axis):
    p=np.asarray(points,float); f=np.asarray(faces)
    if type(axis)!=int or axis not in (0,1,2) or p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(p):
        raise ValueError('valid Cartesian pressure plane required')
    ids=np.unique(f)
    if np.ptp(p[ids,axis])!=0:
        raise ValueError('native ALE requires an exact Cartesian plane; no snapping')
    _one_patch(f)
    vectors,area,centers=_face_geometry(p,f)
    tangential=np.delete(vectors,axis,axis=1)
    signs=np.sign(vectors[:,axis])
    if np.any(tangential!=0) or not np.all(signs==signs[0]) or signs[0]==0:
        raise ValueError('inconsistent Cartesian pressure face orientation')
    total=float(area.sum());normal=np.zeros(3);normal[axis]=signs[0]
    return {'normal_axis':axis,'plane_coordinate_m':float(p[ids[0],axis]),
            'reference_area_m2':total,'pressure_area_m2':total,'retained_area_fraction':1.,
            'pressure_triangles':len(f),'pressure_center_lps_m':(np.sum(centers*area[:,None],axis=0)/total).tolist(),
            'outward_normal_lps':normal.tolist(),'equivalent_circular_radius_m':float(np.sqrt(total/np.pi))}


def derive_ale(source,spec):
    required={'reviewed','boundary_model','ports','physics','solver','wall_supports'}
    if not isinstance(spec,dict) or set(spec)!=required or spec['reviewed'] is not True or spec['boundary_model']!='reviewed_fixed_normal_full_cap':
        raise ValueError('explicit reviewed normal-only end support model required')
    fm,sm,fragment,interface,_,_= _load_source(source)
    d=fragment['fsi']['domains']; f=fm.cells[0].data;t=fm.cell_data['gmsh:physical'][0]
    sf=sm.cells[0].data;st=sm.cell_data['gmsh:physical'][0]
    ports=spec['ports']
    if not isinstance(ports,list) or not ports or any(not isinstance(x,dict) or set(x)!={'tag','axis','solid_end_tag'} or any(type(x[k])!=int for k in x) for x in ports):
        raise ValueError('ordered pressure-to-solid end mapping required')
    tags=[x['tag'] for x in ports];ends=[x['solid_end_tag'] for x in ports]
    if len(set(tags))!=len(tags) or len(set(ends))!=len(ends) or set(t)!={3,*tags} or set(ends)!={11,12} or len(ports)!=2:
        raise ValueError('this full-cap preparation supports two reviewed ends only')
    if {c['tag'] for c in d['solid_constraints']}!=set(ends) or any(sorted(c['components'])!=[0,1,2] for c in d['solid_constraints']):
        raise ValueError('unsupported source solid end constraints; no implicit release')
    if {c['tag'] for c in d['mesh_constraints']}!=set(tags) or any(sorted(c['components'])!=[0,1,2] for c in d['mesh_constraints']):
        raise ValueError('unsupported source mesh end constraints')
    shared=set(map(int,interface));seen=set();rows=[]
    solid_ids=np.unique(sf[st==13])
    lookup={tuple(sm.points[i]):int(i) for i in solid_ids}
    for port in ports:
        tag,axis,et=(port[k] for k in ('tag','axis','solid_end_tag'))
        cap=f[t==tag]; solid_end=sf[st==et]
        row=plane_port(fm.points,cap,axis)
        end_row=plane_port(sm.points,solid_end,axis)
        if end_row['plane_coordinate_m']!=row['plane_coordinate_m'] or end_row['outward_normal_lps']!=row['outward_normal_lps']:
            raise ValueError('solid end must occupy the same oriented Cartesian plane')
        ids=set(map(int,np.unique(cap)));end_ids=set(map(int,np.unique(solid_end)))
        if ids&seen:raise ValueError('pressure caps overlap')
        seen|=ids
        rim=ids&shared
        if not rim or {lookup[tuple(fm.points[i])] for i in rim}!=end_ids&set(map(int,solid_ids)):
            raise ValueError('pressure rim does not match the complete reviewed solid end interface')
        free=ids-shared
        if not free:raise ValueError('no independent normal fluid velocity node on cap')
        row.update({'tag':tag,'solid_end_tag':et,'shared_rim_nodes':len(rim),'free_normal_nodes':len(free)})
        rows.append(row)
    supports=spec['wall_supports']
    if not isinstance(supports,list) or len(supports)!=1 or set(supports[0])!={'tag','stiffness','damping'} or supports[0]['tag']!=14 or any(type(supports[0][k]) not in (int,float) or not np.isfinite(supports[0][k]) or supports[0][k]<0 for k in ('stiffness','damping')) or supports[0]['stiffness']<=0:
        raise ValueError('explicit positive outer-wall support stiffness and nonnegative damping required')
    cfg=_case(fragment,{'ordered_pressure_tags':tags,'rim_tags':[]},spec['physics'],spec['solver'])
    dd=cfg['fsi']['domains']
    dd['mesh_constraints']=[{'tag':r['tag'],'components':[r['normal_axis']]} for r in rows]
    dd['solid_constraints']=[{'tag':r['solid_end_tag'],'components':[r['normal_axis']]} for r in rows]
    dd['wall_supports']=supports
    # The geometry policy is runtime-only upstream. Do not invent a YAML key.
    report={'ports':rows,'ordered_pressure_tags':tags,
            'runtime_external_normal_axes':{str(r['tag']):r['normal_axis'] for r in rows},
            'geometry_and_tags_unchanged':True,'boundary_model_changed':True,
            'scope':'complete caps with explicitly released tangential end motion and reviewed wall support'}
    return cfg,report


_NAMES={'fluid.msh','solid.msh','case.yaml','ports.json','reviewed-spec.json'}

def prepare_ale(source,spec,destination):
    cfg,report=derive_ale(source,spec)
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.ale-fsi-',dir=root.parent))
    try:
        for f in ('fluid.msh','solid.msh'):shutil.copyfile(Path(source)/f,stage/f)
        dump_json(stage/'case.yaml',cfg);dump_json(stage/'ports.json',report);dump_json(stage/'reviewed-spec.json',spec)
        dump_json(stage/'manifest.json',{'schema':'eonmedimage.external-normal-ale-fsi','version':1,'state':'PREPARED_NOT_COUPLED',
            'upstream':UPSTREAM,'source_bundle_sha256':digest(Path(source)/'manifest.json'),'files':{n:digest(stage/n) for n in sorted(_NAMES)}})
        verify_ale(source,stage)
        if root.exists() or root.is_symlink():raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return root


def verify_ale(source,directory):
    root=Path(directory);m=_json(root/'manifest.json')
    if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()) or {p.name for p in root.iterdir()}!=_NAMES|{'manifest.json'} or set(m.get('files',{}))!=_NAMES or (m.get('schema'),m.get('version'),m.get('state'),m.get('upstream'))!=('eonmedimage.external-normal-ale-fsi',1,'PREPARED_NOT_COUPLED',UPSTREAM):
        raise ValueError('invalid complete cap bundle')
    if m['source_bundle_sha256']!=digest(Path(source)/'manifest.json') or any(digest(root/n)!=sha for n,sha in m['files'].items()) or any(digest(root/n)!=digest(Path(source)/n) for n in ('fluid.msh','solid.msh')):
        raise ValueError('complete cap or source checksum mismatch')
    cfg,report=derive_ale(source,_json(root/'reviewed-spec.json'))
    if _json(root/'case.yaml')!=cfg or _json(root/'ports.json')!=report:raise ValueError('complete cap derived semantics mismatch')
    return report


def main(argv=None):
    p=argparse.ArgumentParser(prog='python -m eonmedimage.exchange.ale_ports')
    sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('prepare');a.add_argument('source');a.add_argument('spec');a.add_argument('output')
    a=sub.add_parser('check');a.add_argument('source');a.add_argument('directory')
    a=p.parse_args(argv)
    if a.cmd=='prepare':prepare_ale(a.source,_json(a.spec),a.output)
    else:
        import json
        print(json.dumps(verify_ale(a.source,a.directory),indent=2,allow_nan=False))
    return 0
if __name__=='__main__':raise SystemExit(main())
