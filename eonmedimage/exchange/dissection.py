"""Research anatomy export, deliberately distinct from a solver-ready FSI bundle."""
from pathlib import Path
import os
import shutil
import tempfile
from .bundle import dump_json,digest
from ..io.volume import write_volume
from ..reconstruction import write_obj
from ..vascular.dissection import Dissection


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
        dump_json(stage/'anatomy.json',{'tear_files':tear_files,'report':anatomy.report(),'geometry_role':'visualization_only_not_conforming_FSI'})
        dump_json(stage/'spatial.json',anatomy.true_lumen.spatial.to_dict())
        dump_json(stage/'manifest.json',{'schema':'eonmedimage.dissection-research','version':1,'files':{p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}})
        if root.exists(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root
