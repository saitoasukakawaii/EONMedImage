"""Actual native 0D solver test against independent SI circuit calculation."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import numpy as np
from eonmedimage.exchange.network_workflow import export_network
from eonmedimage.exchange.bundle import digest


def main():
    p=argparse.ArgumentParser(); p.add_argument('--exe',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    root=a.out.resolve(); root.mkdir(parents=True,exist_ok=False); exe=a.exe.resolve(strict=True)
    paths={'coordinate_system':'LPS','units':'mm','paths':[
        {'points':[[0,0,0],[0,0,10],[-6,0,18]],'radii_mm':[2,2,2]},
        {'points':[[0,0,0],[0,0,10],[6,0,18]],'radii_mm':[2,2,2]}]}
    (root/'paths.json').write_text(json.dumps(paths))
    mu=.004; radius=.002; length=.01; R=8*mu*length/(np.pi*radius**4)
    spec={'paths_json':'paths.json','outlet_tags':[2,100],'density_kg_m3':1000.,'viscosity_pa_s':mu,
          'wall_default':{'young_pa':1e6,'thickness_mm':.2,'source':'user_assumption'},
          'native_0d':{'inlet_pressure_pa':1000.,'terminal_loads':{str(k):{'R_pa_s_m3':R,'distal_pressure_pa':0.} for k in [2,100]}}}
    case=export_network(spec,root,root/'network')
    cmd=[str(exe),str(case/'cardio0d.json'),'--out',str(root/'results')]
    proc=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
    (root/'solver.log').write_text(proc.stdout+'\n'+proc.stderr,encoding='utf-8')
    if proc.returncode: raise RuntimeError(f'native 0D solver failure {proc.returncode}: {proc.stderr[-2000:]}')
    with (root/'results/cardio0d.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    expected=1000/(2*R)*1e6 # mL/s: trunk R and parallel (2R || 2R)=R
    got=np.array([float(x['Q_b0001']) for x in rows]); split=np.array([float(x['Q_b0002'])+float(x['Q_b0003']) for x in rows])
    if not len(got) or not np.allclose(got,expected,rtol=1e-7) or not np.allclose(split,got,rtol=1e-8):
        raise ValueError('native resistance network disagrees with independent circuit')
    summary=json.loads((root/'results/cardio0d.json').read_text())
    receipt={'scope':'synthetic steady resistance network, not calibrated patient 0D',
             'expected_trunk_flow_ml_s':expected,'computed_mean_trunk_flow_ml_s':float(got.mean()),
             'relative_error':float(max(abs(got-expected))/abs(expected)),'cycles':summary['cycles'],
             'solver_sha256':digest(exe),'native_1d_qualified':False}
    (root/'receipt.json').write_text(json.dumps(receipt,indent=2)); print(json.dumps(receipt,indent=2))

if __name__=='__main__': main()
