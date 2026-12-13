"""Research anatomy export, deliberately distinct from a solver-ready FSI bundle."""
from pathlib import Path, PurePosixPath
import json
import os
import shutil
import tempfile
from .bundle import dump_json,digest
from ..io.volume import write_volume,read_volume
from ..reconstruction import write_obj
from ..vascular.dissection import Dissection,Tear
from ..core.image import Spatial


def export_dissection(directory,anatomy):
    if not isinstance(anatomy,Dissection): raise TypeError('Dissection required')
    root=Path(directory).resolve()
    if root.exists(): raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.eonmedimage-dissection-',dir=root.parent))
    try:
        (stage/'masks').mkdir(); (stage/'geometry').mkdir()
        for k in ('true_lumen','false_lumen','flap','wall','thrombus'):
            v=getattr(anatomy,k)
            if v is not None: write_volume(v,stage/'masks'/f'{k}.npz')
        tear_files=[]
        for i,t in enumerate(anatomy.tears,1):
            p=f'masks/tear_{i}.npz'; write_volume(t.mask,stage/p); tear_files.append({'name':t.name,'path':p})
        for k,s in anatomy.surfaces().items(): write_obj(s,stage/'geometry'/f'{k}.obj')
        dump_json(stage/'anatomy.json',{'tear_files':tear_files,'report':anatomy.report(),'geometry_role':'visualization_only_not_conforming_FSI',**({'allow_disconnected_false_lumen':True} if anatomy.allow_disconnected_false_lumen else {})})
        dump_json(stage/'spatial.json',anatomy.true_lumen.spatial.to_dict())
        dump_json(stage/'manifest.json',{'schema':'eonmedimage.dissection-research','version':1,'files':{p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}})
        check_dissection(stage)
        if root.exists(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root


def _read_json(path):
    def unique(pairs):
        obj=dict(pairs)
        if len(obj)!=len(pairs): raise ValueError('duplicate JSON keys')
        return obj
    def reject(value): raise ValueError('non-finite JSON number')
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique,parse_constant=reject)


def load_dissection(directory):
    """Verify the exact portable file set, reconstruct masks and rederive anatomy."""
    root=Path(directory).resolve()
    if any(p.is_symlink() for p in root.rglob('*')): raise ValueError('bundle contains symlink')
    manifest=_read_json(root/'manifest.json')
    if manifest.get('schema')!='eonmedimage.dissection-research' or manifest.get('version')!=1 or not isinstance(manifest.get('files'),dict):
        raise ValueError('unsupported dissection bundle schema')
    files=manifest['files']
    present={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}-{'manifest.json'}
    if set(files)!=present: raise ValueError('dissection manifest file set mismatch')
    for name,sha in files.items():
        relative=PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or relative.as_posix()!=name or '\\' in name or ':' in name:
            raise ValueError('unsafe manifest path')
        if not isinstance(sha,str) or digest(root/name)!=sha: raise ValueError('dissection checksum mismatch')
    info=_read_json(root/'anatomy.json')
    if info.get('geometry_role')!='visualization_only_not_conforming_FSI':
        raise ValueError('unexpected dissection geometry role')
    expected={'anatomy.json','spatial.json','geometry/fluid.obj','geometry/flap.obj',
              'masks/true_lumen.npz','masks/false_lumen.npz','masks/flap.npz'}
    def read(k): return read_volume(root/k,'mask')
    optional={}
    for k in ('wall','thrombus'):
        p=f'masks/{k}.npz'
        if p in files:
            expected.update((p,f'geometry/{k}.obj')); optional[k]=read(p)
    tears=[]
    for i,item in enumerate(info['tear_files'],1):
        name=f'masks/tear_{i}.npz'
        if item['path']!=name: raise ValueError('invalid tear file sequence')
        expected.add(name); tears.append(Tear(item['name'],read(name)))
    if expected!=set(files): raise ValueError('unexpected or missing dissection files')
    d=Dissection(read('masks/true_lumen.npz'),read('masks/false_lumen.npz'),
                 read('masks/flap.npz'),tuple(tears),allow_disconnected_false_lumen=info.get('allow_disconnected_false_lumen',False),**optional)
    if not d.true_lumen.spatial.same(Spatial.from_dict(_read_json(root/'spatial.json'))):
        raise ValueError('dissection spatial metadata mismatch')
    if info.get('report')!=d.report(): raise ValueError('dissection anatomy report mismatch')
    return d


def check_dissection(directory):
    """Check data integrity and anatomical report; OBJ checksums are not mesh QA."""
    anatomy=load_dissection(directory)
    return {'schema':'eonmedimage.dissection-research','version':1,
            'geometry_role':'visualization_only_not_conforming_FSI',
            'report':anatomy.report()}
