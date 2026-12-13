"""Reviewed native 0D/1D closed network input and auditable port bindings.

This passive closed-loop verification has finite storage, not prescribed
fixed pressure boundaries or an inferred heart pump. It is not calibrated
physiology. RCR distal pressure is the initial shared return reservoir
pressure; later it is the live reservoir pressure.
"""
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
from .native_cardio1d import verify_native
from .rcr import rcr_load,native_0d_rcr,eonsim_outlet,_MMHG
from .bundle import digest,dump_json


def _positive(x,name):
    if type(x) not in (float,int) or not np.isfinite(x) or x<=0: raise ValueError('positive '+name+' required')
    return float(x)


def _reservoir(name,s):
    if set(s)!={'compliance_m3_pa','zero_pressure_volume_m3','initial_pressure_pa','external_pressure_pa'}:
        raise ValueError('explicit reservoir properties required')
    c=_positive(s['compliance_m3_pa'],'reservoir compliance')
    if not np.isfinite(list(s.values())).all() or s['zero_pressure_volume_m3']<0:
        raise ValueError('invalid reservoir reference state')
    v=s['zero_pressure_volume_m3']+c*(s['initial_pressure_pa']-s['external_pressure_pa'])
    if v<=0: raise ValueError('positive reservoir initial volume required')
    return {'type':'C','name':name,'C':c*_MMHG*1e6,'V0':s['zero_pressure_volume_m3']*1e6,
            'Vinit':v*1e6,'Pext':s['external_pressure_pa']/_MMHG}


def prepare_coupled(native_dir,spec,dest):
    report=verify_native(native_dir)
    if not isinstance(spec,dict) or set(spec)!={'reviewed','nonoverlapping','pressure_reference','source','return_reservoir',
                 'root_resistance_pa_s_m3','return_resistance_pa_s_m3','terminal_loads','period_s'}:
        raise ValueError('complete reviewed closed-loop specification required')
    if spec['reviewed'] is not True or spec['nonoverlapping'] is not True or spec['pressure_reference']!=report['pressure_reference']:
        raise ValueError('reviewed nonoverlapping domains and common pressure datum required')
    period=_positive(spec['period_s'],'period')
    native=json.loads((Path(native_dir)/'cardio1d.yaml').read_text())
    if not np.isclose(period,native['solver']['Period'],rtol=0,atol=1e-12):
        raise ValueError('native 1D and 0D period differ')
    ports=report['ports']; leaves={str(p['patch_tag']) for p in ports if p['end']=='outlet'}
    if set(spec['terminal_loads'])!=leaves: raise ValueError('one explicit RCR per leaf port')
    if len([p for p in ports if p['end']=='inlet'])!=1: raise ValueError('one native inlet required')
    source=_reservoir('source_storage',spec['source']); ret=_reservoir('return_storage',spec['return_reservoir'])
    rootR=_positive(spec['root_resistance_pa_s_m3'],'root resistance')*1e-6/_MMHG
    returnR=_positive(spec['return_resistance_pa_s_m3'],'return resistance')*1e-6/_MMHG
    modules=[source,ret,{'type':'R','name':'return_leg','from':'return_storage','to':'source_storage','R':returnR}]
    bindings=[]; outlet_maps=[]
    for p in ports:
        node=int(p['native_node']); name=f'interface_{node}'
        modules.append({'type':'Junction','name':name})
        bindings.append({'native_node':node,'node0d':name,'patch_tag':p['patch_tag'],
                         'native1d_outward_to_0d_inward_sign':1,'pressure_sign':1})
        if p['end']=='inlet':
            modules.append({'type':'R','name':'root_leg','from':'source_storage','to':name,'R':rootR})
        else:
            entry=spec['terminal_loads'][str(p['patch_tag'])]
            if set(entry)!={'rcr','zero_pressure_volume_m3','external_pressure_pa'}:
                raise ValueError('explicit RCR storage references required')
            load=rcr_load(entry['rcr'])
            if not np.isclose(load['distal_pressure_pa'],spec['return_reservoir']['initial_pressure_pa'],rtol=0,atol=1e-8):
                raise ValueError('RCR distal pressure must match initial return reservoir')
            modules.append(native_0d_rcr(load,name=f'load_{node}',upstream=name,downstream='return_storage',
                  zero_pressure_volume_m3=entry['zero_pressure_volume_m3'],external_pressure_pa=entry['external_pressure_pa']))
            outlet_maps.append(eonsim_outlet(load,p['patch_tag']))
    cfg={'title':'Reviewed passive native 0D/1D closed network','hr':60/period,
         'integrator':'backward_euler','steps_per_cycle':100,'max_cycles':20,'tol':1e-8,'modules':modules}
    root=Path(dest).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.eon-coupled-',dir=root.parent))
    try:
        shutil.copyfile(Path(native_dir)/'cardio1d.yaml',stage/'cardio1d.yaml')
        shutil.copyfile(Path(native_dir)/'ports.json',stage/'ports.json')
        dump_json(stage/'cardio0d.json',cfg)
        dump_json(stage/'bindings.json',{'schema':'eonmedimage.native-0d1d-bindings','version':1,
                  'bindings':bindings,'units':'SI','pressure_reference':spec['pressure_reference'],
                  'scope':'closed passive native network; 0D pressures in native mmHg units'})
        dump_json(stage/'rcr-fixed-distal-fragments.json',{'scope':'alternative fixed distal pressure EONSim fragments; not simultaneously coupled to the live 0D return reservoir','outlets':outlet_maps})
        dump_json(stage/'reviewed-spec.json',spec)
        dump_json(stage/'manifest.json',{'schema':'eonmedimage.native-0d1d-case','version':1,
                   'native_manifest_sha256':digest(Path(native_dir)/'manifest.json'),'files':{p.name:digest(p) for p in stage.iterdir()},
                   'state':'PREPARED_NOT_SOLVED'})
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root


def verify_coupled(root):
    root=Path(root)
    if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()): raise ValueError('unsafe case directory')
    m=json.loads((root/'manifest.json').read_text())
    required={'cardio1d.yaml','ports.json','cardio0d.json','bindings.json','rcr-fixed-distal-fragments.json','reviewed-spec.json'}
    if (m.get('schema'),m.get('version'),m.get('state'))!=('eonmedimage.native-0d1d-case',1,'PREPARED_NOT_SOLVED') or set(m['files'])!=required or {p.name for p in root.iterdir()}!=required|{'manifest.json'}:
        raise ValueError('invalid coupled case schema/file set')
    if any(digest(root/p)!=sha for p,sha in m['files'].items()): raise ValueError('coupled case checksum mismatch')
    return m
