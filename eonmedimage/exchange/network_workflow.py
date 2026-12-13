"""Versioned neutral network and optional native 0D input, atomically published."""
import json
import os
from pathlib import Path
import shutil
import tempfile
from .bundle import dump_json,digest
from .cardio_network import tree_from_paths,network_si,native_0d_resistive
from ..vascular.paths import VesselPath


def export_network(spec,base,destination):
    if not isinstance(spec,dict) or set(spec)-{'paths_json','outlet_tags','density_kg_m3','viscosity_pa_s','wall','wall_default','native_0d'}:
        raise ValueError('unknown network specification fields')
    if ('wall' in spec)==('wall_default' in spec): raise ValueError('choose explicit per-branch wall or reviewed constant default')
    doc=json.loads((Path(base)/spec['paths_json']).read_text(encoding='utf-8'))
    if doc.get('coordinate_system')!='LPS' or doc.get('units')!='mm': raise ValueError('explicit LPS/mm centerline input required')
    paths=[VesselPath(x['points'],x['radii_mm']) for x in doc['paths']]
    b=tree_from_paths(paths,spec['outlet_tags'])
    wall=spec.get('wall',{x.id:spec.get('wall_default') for x in b})
    net=network_si(b,density=spec['density_kg_m3'],viscosity=spec['viscosity_pa_s'],wall=wall)
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.eon-network-',dir=root.parent))
    try:
        dump_json(stage/'network.si.json',net)
        if 'native_0d' in spec: dump_json(stage/'cardio0d.json',native_0d_resistive(net,**spec['native_0d']))
        dump_json(stage/'manifest.json',{'schema':'eonmedimage.network-bundle','version':1,
                  'files':{p.name:digest(p) for p in stage.iterdir() if p.is_file()},
                  'native_1d_qualified':False,'scope':'geometry-derived estimates; explicit terminal loads required'})
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root
