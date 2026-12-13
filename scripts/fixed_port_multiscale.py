"""New native 0D/1D/3D synthetic fixture and independent receipt audit.

No patients, physiological material fit or actual cardiac-period claim.
The geometry uses an explicitly changed fixed annulus boundary model.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.fixed_ports import prepare_external_fsi,verify_external_fsi
from eonmedimage.exchange.network_workflow import export_network
from eonmedimage.exchange.native_cardio1d import export_native,verify_native
from eonmedimage.exchange.port_crosswalk import match_patch_geometry
from eonmedimage.exchange.coupling_ledger import audit_ledger


def setup(root):
    root.mkdir(parents=True,exist_ok=False)
    from eonmesh.bundle import build
    recipe={'version':1,'units':'mm','geometry':{'type':'tube',
        'stations':[{'x':0,'radius':20,'thickness':3},{'x':40,'radius':20,'thickness':3}],
        'sectors':8,'radial_layers':3,'growth':2.,'wall_layers':1,'axial_size':20.}}
    dump_json(root/'recipe.json',recipe);build(root/'recipe.json',root/'mesh')
    spec={'reviewed':True,'cap_policy':'reviewed_clamped_annulus','minimum_area_fraction':.6,
          'pressure_tags':[1,2],
          'physics':{'dt':.002,'steps':4,'density':1060.,'viscosity':.004,'solid_density':1100.,'young':1e5,'poisson':.3},
          'solver':{'relative_tolerance':1e-9,'absolute_tolerance':1e-12,'maximum_iterations':30,
                    'fields':{k:{'residual_scale':v} for k,v in [('velocity',1e-3),('pressure',1e-7),('mesh',1e-4),('structure',1e-3)]}}}
    fixed=prepare_external_fsi(root/'mesh',spec,root/'fixed');report=verify_external_fsi(root/'mesh',fixed)
    port=report['ports'][0]; r=port['equivalent_circular_radius_m']*1000
    point=np.array(port['pressure_center_lps_m'])*1000
    # 1D extension lies upstream of the 3D domain, shares only the reviewed
    # cap location, and has equal circular-equivalent reference area.
    start=point+20*np.array(port['outward_normal_lps'])
    paths={'coordinate_system':'LPS','units':'mm','paths':[{'points':[start.tolist(),point.tolist()],'radii_mm':[r,r]}]}
    dump_json(root/'paths.json',paths)
    neutral=export_network({'paths_json':'paths.json','outlet_tags':[2],'density_kg_m3':1060.,
              'viscosity_pa_s':.004,'wall_default':{'young_pa':7e5,'thickness_mm':.1*r,'source':'user_assumption'}},root,root/'neutral')
    native=export_native(neutral,{'reviewed':True,'reference_pressure_pa':.5,'external_pressure_pa':0.,
             'pressure_reference':'common_static_pressure_datum','period_s':.8,'max_dx_m':.004},root/'native')
    ports=verify_native(native)
    cross=match_patch_geometry(ports,[{'patch_tag':x['tag'],'center_lps_m':x['pressure_center_lps_m'],
           'outward_normal_lps':x['outward_normal_lps'],'area_m2':x['pressure_area_m2']} for x in report['ports']],
           reviewed=True,relation='adjacent_coupled_domain',position_tol_m=1e-8,area_relative_tol=.001,
           pairs=[{'native_node':2,'mesh_tag':1}])
    dump_json(root/'crosswalk.json',cross)
    # Two passive storage nodes and resistive legs. A tiny pressure gradient
    # drives a synthetic response; this is not a prescribed patient waveform.
    fixture={'schema':'eonmedimage.synthetic-native-0d1d3d','version':1,'reviewed':True,'nonoverlapping':True,
             'pressure_reference':'common_static_pressure_datum','dt_s':.002,'steps':2,
             'source_pressure_pa':1.,'return_pressure_pa':.1,'reference_volume_m3':1e-5,
             'compliance_m3_pa':1e-7,'proximal_resistance_pa_s_m3':2e7,'distal_resistance_pa_s_m3':2e7,
             'return_resistance_pa_s_m3':1e8,
             'native_fsi_manifest_sha256':digest(fixed/'manifest.json'),'native_1d_manifest_sha256':digest(native/'manifest.json'),
             'crosswalk_sha256':digest(root/'crosswalk.json'),
             'junctions':[[['0D',0],['1D',0]],[['1D',1],['3D',0]],[['3D',1],['0D',1]]],
             'scope':'synthetic held-pressure fixed-core closed loop; not clinical'}
    dump_json(root/'fixture.json',fixture)
    print('FIXED_CORES',json.dumps(report['ports'],allow_nan=False))


def audit(root,results):
    verify_external_fsi(root/'mesh',root/'fixed');verify_native(root/'native')
    fixture=json.loads((root/'fixture.json').read_text())
    for key,path in [('native_fsi_manifest_sha256',root/'fixed/manifest.json'),
                     ('native_1d_manifest_sha256',root/'native/manifest.json'),('crosswalk_sha256',root/'crosswalk.json')]:
        if fixture[key]!=digest(path):raise ValueError('fixture input checksum mismatch')
    rows=[json.loads(line) for line in (results/'ledger.jsonl').read_text().splitlines() if line.strip()]
    r=audit_ledger(rows,domain_ports={'0D':[0,1],'1D':[0,1],'3D':[0,1]},junctions=fixture['junctions'],
         abs_volume_m3=5e-13,abs_pressure_pa=1e-8,abs_work_j=1e-12,storage_abs_m3=1e-11,storage_relative=.03)
    expected=fixture['dt_s']*fixture['steps']
    if len(rows)!=fixture['steps'] or not math.isclose(r['end_time_s'],expected,rel_tol=0,abs_tol=1e-12):
        raise ValueError('missing accepted native coupled windows')
    max_3d=max(abs(p['inward_volume_m3']) for row in rows for p in row['domains']['3D']['ports'])
    max_1d=max(abs(p['inward_volume_m3']) for row in rows for p in row['domains']['1D']['ports'])
    if min(max_3d,max_1d)<=1e-14:raise ValueError('nonzero native exchanges required')
    r.update({'max_3d_inward_volume_m3':max_3d,'max_1d_inward_volume_m3':max_1d,
              'fixture_sha256':digest(root/'fixture.json'),'raw_ledger_sha256':digest(results/'ledger.jsonl')})
    dump_json(results/'receipt.json',r);print(json.dumps(r,indent=2,allow_nan=False))
    if not r['passed']:raise SystemExit(1)


def compare(a,b):
    one=[json.loads(x) for x in (a/'ledger.jsonl').read_text().splitlines()]
    two=[json.loads(x) for x in (b/'ledger.jsonl').read_text().splitlines()]
    if len(one)!=len(two):raise ValueError('rank-dependent accepted count')
    maxv=maxp=maxinventory=0.
    for r,s in zip(one,two):
        if (r['t0'],r['t1'])!=(s['t0'],s['t1']):raise ValueError('rank-dependent clocks')
        for name in r['domains']:
            x,y=r['domains'][name],s['domains'][name]
            for key in ('volume_before_m3','volume_after_m3'):
                dv=abs(x[key]-y[key]);maxinventory=max(maxinventory,dv)
                if dv>1e-11+1e-8*max(abs(x[key]),abs(y[key])):raise ValueError('MPI inventory mismatch')
            for p,q in zip(x['ports'],y['ports']):
                if p['id']!=q['id']:raise ValueError('rank-dependent port order')
                dv=abs(p['inward_volume_m3']-q['inward_volume_m3']);dp=abs(p['pressure_pa']-q['pressure_pa'])
                maxv=max(maxv,dv);maxp=max(maxp,dp)
                if dv>5e-13+1e-4*max(abs(p['inward_volume_m3']),abs(q['inward_volume_m3'])) or dp>1e-3:
                    raise ValueError('MPI native coupled interface mismatch')
    print(json.dumps({'max_rank_volume_difference_m3':maxv,'max_rank_pressure_difference_pa':maxp,'max_rank_inventory_difference_m3':maxinventory,'passed':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('setup');a.add_argument('root',type=Path)
    a=s.add_parser('audit');a.add_argument('root',type=Path);a.add_argument('results',type=Path)
    a=s.add_parser('compare');a.add_argument('one',type=Path);a.add_argument('two',type=Path)
    a=p.parse_args()
    if a.cmd=='setup':setup(a.root.resolve())
    elif a.cmd=='audit':audit(a.root.resolve(),a.results.resolve())
    else:compare(a.one.resolve(),a.two.resolve())
