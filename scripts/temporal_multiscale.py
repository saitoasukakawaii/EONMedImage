"""New BDF2 and generalized-alpha three-domain consumer, independent audit."""
import argparse
import json
from pathlib import Path
import math
import numpy as np
from ale_port_multiscale import setup as setup_ale,compare as compare_ale
from eonmedimage.exchange.ale_ports import verify_ale
from eonmedimage.exchange.native_cardio1d import verify_native
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.temporal_ledger import audit_temporal_ledger

SCHEMES=('bdf2','generalized_alpha')

def setup(root):
    setup_ale(root)
    path=root/'fixture.json'
    f=json.loads(path.read_text())
    f.update({'steps_s':[4/2048,3/2048,5/2048,4/2048],
              'rho_infinity':.5,'schemes_3d':list(SCHEMES),
              'coupling_revision':'e60a79b86fad0c66568ba2231f661c72032e9ca6',
              'scope':'synthetic nonuniform mixed-order held-pressure closed loop; not physiological or global second order'})
    path.write_text(json.dumps(f,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8')

def audit(root,result,scheme):
    fixture=json.loads((root/'fixture.json').read_text())
    if scheme not in fixture['schemes_3d']:raise ValueError('unreviewed temporal scheme')
    report=verify_ale(root/'mesh',root/'ale');verify_native(root/'native')
    for key,p in [('native_fsi_manifest_sha256',root/'ale/manifest.json'),('native_1d_manifest_sha256',root/'native/manifest.json'),('crosswalk_sha256',root/'crosswalk.json')]:
        if fixture[key]!=digest(p):raise ValueError('temporal fixture input mismatch')
    rows=[json.loads(l) for l in (result/'ledger.jsonl').read_text().splitlines() if l.strip()]
    a=audit_temporal_ledger(rows,scheme=scheme,steps_s=fixture['steps_s'],rho_infinity=fixture['rho_infinity'],junctions=fixture['junctions'])
    refs={p['tag']:p['reference_area_m2'] for p in report['ports']}
    max_area=max_q=max_inventory=max_normal=0.
    for row in rows:
        g=row['geometry']
        if {p['tag'] for p in g['ports']}!=set(refs):raise ValueError('missing complete cap geometry')
        max_inventory=max(max_inventory,abs(g['independent_volume_m3']-row['domains']['3D']['volume_after_m3']))
        for p in g['ports']:
            tag=p['tag'];max_area=max(max_area,abs(p['area_m2']/refs[tag]-1))
            max_normal=max(max_normal,p['max_normal_displacement_m'])
            max_q=max(max_q,abs(p['independent_outward_flow_m3_s']-p['native_outward_flow_m3_s']))
            if abs(p['area_m2']-p['native_area_m2'])>1e-13 or abs(p['independent_outward_flow_m3_s']-p['native_outward_flow_m3_s'])>1e-12:
                raise ValueError('accepted endpoint independent geometry/flux error')
    if max_area<=1e-10 or max_normal!=0. or max_inventory>1e-12 or not (result/'replay.ok').is_file():
        raise ValueError('actual tangential motion or replay gate failed')
    if max(abs(p['inward_volume_m3']) for r in rows for p in r['domains']['3D']['ports'])<=1e-14:
        raise ValueError('nonzero actual native 3D exchange required')
    a.update({'max_fractional_cap_area_change':max_area,'max_endpoint_flux_error_m3_s':max_q,
              'max_independent_fluid_volume_error_m3':max_inventory,'max_normal_displacement_m':max_normal,
              'same_partition_replay':True,'fixture_sha256':digest(root/'fixture.json'),
              'raw_ledger_sha256':digest(result/'ledger.jsonl')})
    dump_json(result/'receipt.json',a);print(json.dumps(a,indent=2,allow_nan=False))
    if not a['passed']:raise SystemExit(1)

def compare(one,two):
    compare_ale(one,two)
    a=[json.loads(l) for l in (one/'ledger.jsonl').read_text().splitlines()]
    b=[json.loads(l) for l in (two/'ledger.jsonl').read_text().splitlines()]
    diff={}
    for r,s in zip(a,b):
        if r['scheme']!=s['scheme']:raise ValueError('MPI scheme mismatch')
        for x,y in zip(r['temporal'],s['temporal']):
            if x['id']!=y['id'] or x['time_order']!=y['time_order']:raise ValueError('MPI temporal identity')
            for k in ('evaluation_s','stage_pressure_pa','stage_outward_flow_m3_s','integral_rate_m3_s','integral_power_w'):
                d=abs(x[k]-y[k]);diff[k]=max(diff.get(k,0.),d)
                tol=1e-9 if k=='stage_pressure_pa' else 1e-12
                if d>tol+1e-6*max(abs(x[k]),abs(y[k])):raise ValueError('MPI temporal receipt differs: '+k)
    print(json.dumps({'mpi_temporal_max_differences':diff,'passed':True},allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('setup');a.add_argument('root',type=Path)
    a=s.add_parser('audit');a.add_argument('root',type=Path);a.add_argument('result',type=Path);a.add_argument('scheme',choices=SCHEMES)
    a=s.add_parser('compare');a.add_argument('one',type=Path);a.add_argument('two',type=Path)
    a=p.parse_args()
    if a.cmd=='setup':setup(a.root.resolve())
    elif a.cmd=='audit':audit(a.root.resolve(),a.result.resolve(),a.scheme)
    else:compare(a.one.resolve(),a.two.resolve())
