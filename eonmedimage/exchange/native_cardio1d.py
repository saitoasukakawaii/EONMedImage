"""Native EONCardio1D external-terminal configuration and explicit crosswalk.

The arterial reference area is at Pext + Pd. No stress-free geometry or
physiological material calibration is inferred from an image.
"""
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from collections import Counter
import numpy as np
from ..vascular.paths import VesselPath
from ..vascular.tree import Branch, validate_tree
from .bundle import digest,dump_json

NATIVE_REVISION='bf0c7bb99e3207eb3f0b4db32e06dcc5afbf2c50'


def _positive(value,name):
    if type(value) not in (float,int) or not np.isfinite(value) or value<=0:
        raise ValueError('positive finite '+name+' required')
    return float(value)


def read_network_bundle(directory):
    root=Path(directory).resolve()
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema')!='eonmedimage.network-bundle' or manifest.get('version')!=1:
        raise ValueError('unsupported neutral network bundle')
    files=manifest.get('files')
    if not isinstance(files,dict) or 'network.si.json' not in files or set(files)-{'network.si.json','cardio0d.json'}:
        raise ValueError('unexpected neutral network bundle file set')
    if {p.name for p in root.iterdir()}!=set(files)|{'manifest.json'}:
        raise ValueError('neutral bundle file set mismatch')
    for name,sha in files.items():
        p=root/name
        if not p.is_file() or p.is_symlink() or digest(p)!=sha:
            raise ValueError('neutral network checksum mismatch')
    return json.loads((root/'network.si.json').read_text(encoding='utf-8'))


def _validated_network(network):
    if (network.get('schema'),network.get('version'),network.get('units'),network.get('coordinate_system'))!=('eonmedimage.cardio-network',1,'SI','LPS'):
        raise ValueError('version 1 SI/LPS network required')
    rho=_positive(network['density_kg_m3'],'density')
    mu=_positive(network['viscosity_pa_s'],'viscosity')
    rows=network['branches']
    if not isinstance(rows,list) or not rows or len(rows)>10000:
        raise ValueError('nonempty bounded branch list required')
    bs=[]
    for b in rows:
        bid=b['id']
        if not isinstance(bid,str) or not bid or not bid.isascii() or not all(c.isalnum() or c in '_-' for c in bid):
            raise ValueError('safe unique branch ID required')
        path=VesselPath(np.asarray(b['points_m'],float)*1000,np.asarray(b['radius_m'],float)*1000)
        if not np.allclose(np.asarray(b['s_m'],float),path.arc_length*1e-3,atol=1e-10,rtol=1e-8) or not np.isclose(b['length_m'],path.arc_length[-1]*1e-3,atol=1e-10,rtol=1e-8):
            raise ValueError('centerline arc-length metadata differs from points')
        if not np.allclose(np.asarray(b['area_m2'],float),np.pi*(path.radii*1e-3)**2,atol=1e-14,rtol=1e-8):
            raise ValueError('radius/area metadata mismatch')
        if b['from_node']!=('inlet' if b['parent'] is None else b['parent']+'_end') or b['to_node']!=bid+'_end':
            raise ValueError('neutral node identities do not match branch tree')
        bs.append(Branch(bid,path,b['parent'],'',b['outlet_tag']))
    result=validate_tree(bs,junction_tolerance_mm=1e-6)
    if result['root']!=network['root']: raise ValueError('root mismatch')
    degrees=Counter(b.parent for b in bs if b.parent is not None)
    if max(degrees.values(),default=0)>3: raise ValueError('native junction supports at most three daughters')
    lookup={b['id']:b for b in rows}
    order=[]; pending=[result['root']]
    while pending:
        k=pending.pop(0); order.append(lookup[k])
        pending.extend(sorted(b.id for b in bs if b.parent==k))
    return rho,mu,order


def native_config(network,*,reviewed,reference_pressure_pa,external_pressure_pa,
                  period_s,max_dx_m,poisson_ratio=.5,cfl=.5,max_relative_volume_error=.02,
                  max_relative_resistance_error=.03,pressure_reference,
                  allow_variable_wall=False,max_relative_thickness_error=.03):
    """Resample onto the native uniform face grid; reject unrepresentable walls.

    Constant h0 or exact constant h/r are the native thickness laws supported
    here. Arbitrary varying image thickness must not silently become a mean.
    Node IDs are contiguous topology IDs, not EONMesh physical tags.
    """
    if type(allow_variable_wall)!=bool or not np.isfinite(max_relative_thickness_error) or not 0<max_relative_thickness_error<=.1:
        raise ValueError('explicit bounded wall resampling policy required')
    if reviewed is not True or pressure_reference!='common_static_pressure_datum':
        raise ValueError('explicit reviewed pressure datum and assumptions required')
    vals=(reference_pressure_pa,external_pressure_pa,poisson_ratio,cfl,max_relative_volume_error,max_relative_resistance_error)
    if not np.isfinite(vals).all() or not 0<=poisson_ratio<=.5 or not 0<cfl<1 or not 0<max_relative_volume_error<=.1 or not 0<max_relative_resistance_error<=.1:
        raise ValueError('invalid native pressure/material/discretization controls')
    period=_positive(period_s,'period'); dx=_positive(max_dx_m,'max dx')
    rho,mu,branches=_validated_network(network)
    nodes={'inlet':1}
    for b in branches: nodes[b['to_node']]=len(nodes)+1
    entries=[]; ports=[]; diagnostics=[]
    for b in branches:
        x=np.asarray(b['s_m'],float); r=np.asarray(b['radius_m'],float); h=np.asarray(b['wall_thickness_m'],float)
        if h.shape!=r.shape or not np.isfinite(h).all() or (h<=0).any() or b['wall_source'] not in ('user_assumption','image_derived_estimate'):
            raise ValueError('reviewed aligned wall data required')
        E=_positive(b['young_pa'],'Young modulus')
        if np.allclose(h,h[0],rtol=1e-9,atol=1e-14):
            law={'h0':float(h[0])}; wall_mode='constant_h0'
        elif np.allclose(h/r,h[0]/r[0],rtol=1e-9,atol=1e-12):
            law={'hR':float(h[0]/r[0])}; wall_mode='constant_h_over_r'
        elif allow_variable_wall:
            law={}; wall_mode='piecewise_linear_hLists'
        else: raise ValueError('native h0/hR cannot represent arbitrary variable wall thickness without explicit hLists opt-in: '+b['id'])
        M=max(2,math.ceil(float(x[-1])/dx))
        if M>100000: raise ValueError('native cell budget exceeded')
        xi=np.linspace(0,float(x[-1]),M+1); ri=np.interp(xi,x,r); rm=(ri[:-1]+ri[1:])/2; ds=np.diff(xi)
        hi=np.interp(xi,x,h)
        if wall_mode=='piecewise_linear_hLists': law={'hLists':hi.tolist()}
        original_h=np.interp(x,xi,hi)
        h_error=float(np.max(abs(original_h/h-1)))
        if h_error>max_relative_thickness_error: raise ValueError('wall resampling error exceeds gate; refine max_dx_m: '+b['id'])
        # Exact integral of piecewise-linear radius squared and inverse fourth power.
        seg=np.diff(x); a,beta=r[:-1],r[1:]
        V=float(np.sum(np.pi*seg*(a*a+a*beta+beta*beta)/3))
        R=float(np.sum((8*mu/np.pi)*seg*(a*a+a*beta+beta*beta)/(3*a**3*beta**3)))
        nativeV=float(np.sum(np.pi*rm**2*ds)); nativeR=float(np.sum(8*mu*ds/(np.pi*rm**4)))
        errV=abs(nativeV/V-1); errR=abs(nativeR/R-1)
        if errV>max_relative_volume_error or errR>max_relative_resistance_error:
            raise ValueError('native uniform-grid geometry budget exceeded; refine max_dx_m: '+b['id'])
        v={'label':b['id'],'sn':nodes[b['from_node']],'tn':nodes[b['to_node']],
           'L':float(x[-1]),'M':M,'xLists':xi.tolist(),'RLists':ri.tolist(),'E':E,
           'vesselType':'artery','wellBalancedArtery':True,'Pd':float(reference_pressure_pa-external_pressure_pa),
           'Pext':float(external_pressure_pa),'gamma_profile':2,**law}
        if b['parent'] is None: v['inlet']='external'
        if b['outlet_tag'] is not None: v['outletType']='external'
        p=np.asarray(b['points_m'],float)
        def terminal(index,delta,tag,node,role,radius):
            tangent=delta/np.linalg.norm(delta)
            return {'patch_tag':tag,'native_node':node,'branch_id':b['id'],'end':role,
                    'point_lps_m':p[index].tolist(),'outward_axis_lps':tangent.tolist(),
                    'reference_area_m2':float(np.pi*radius**2),
                    'axial_to_outward_sign':-1 if role=='inlet' else 1}
        if b['parent'] is None:
            ports.append(terminal(0,p[0]-p[1],1,v['sn'],'inlet',r[0]))
        if b['outlet_tag'] is not None:
            ports.append(terminal(-1,p[-1]-p[-2],int(b['outlet_tag']),v['tn'],'outlet',r[-1]))
        entries.append(v)
        diagnostics.append({'branch_id':b['id'],'cells':M,'wall_law':wall_mode,'wall_source':b['wall_source'],
              'reference_polyline_volume_m3':V,'native_cell_volume_m3':nativeV,
              'relative_volume_error':errV,'relative_resistance_error':errR,'max_relative_thickness_error':h_error})
    cfg={'blood':{'rho':rho,'mu':mu,'sigma':float(poisson_ratio)},
         'solver':{'Period':period,'Ccfl':float(cfl),'couplingParallel':False},'network':entries}
    report={'schema':'eonmedimage.cardio1d-external','version':1,'native_reference_commit':NATIVE_REVISION,
            'pressure_reference':pressure_reference,'initial_luminal_pressure_pa':float(reference_pressure_pa),
            'external_pressure_pa':float(external_pressure_pa),'ports':sorted(ports,key=lambda x:x['native_node']),
            'geometry':diagnostics,'reference_volume_m3':sum(x['native_cell_volume_m3'] for x in diagnostics),
            'units':'SI','scope':'native arterial external-terminal input; no patient calibration or coupled time advance'}
    return cfg,report


def export_native(directory,spec,destination):
    network=read_network_bundle(directory)
    cfg,report=native_config(network,**spec)
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.native1d-',dir=root.parent))
    try:
        # JSON is valid YAML and is parsed directly by native yaml-cpp.
        dump_json(stage/'cardio1d.yaml',cfg)
        dump_json(stage/'ports.json',report)
        dump_json(stage/'manifest.json',{'schema':'eonmedimage.native-cardio1d-bundle','version':1,
                   'neutral_manifest_sha256':digest(Path(directory)/'manifest.json'),
                   'files':{p.name:digest(p) for p in stage.iterdir()}})
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root


def verify_native(directory):
    root=Path(directory).resolve()
    m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if (m.get('schema'),m.get('version'))!=('eonmedimage.native-cardio1d-bundle',1) or set(m.get('files',{}))!={'cardio1d.yaml','ports.json'} or {p.name for p in root.iterdir()}!={'manifest.json','cardio1d.yaml','ports.json'}:
        raise ValueError('unexpected native bundle schema/file set')
    for name,sha in m['files'].items():
        if (root/name).is_symlink() or digest(root/name)!=sha: raise ValueError('native bundle checksum mismatch')
    return json.loads((root/'ports.json').read_text(encoding='utf-8'))
