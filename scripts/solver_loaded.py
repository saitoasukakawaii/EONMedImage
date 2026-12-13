"""Nonzero pressure and time-varying inlet, three-repository research regression.

Three distinct short time-step sizes under the same synthetic physical load.
Checks accepted-step residual, positive Jacobians, nontrivial velocity and
solid displacement and field convergence trend; no clinical accuracy claim.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument('--eonsim',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); exe=args.eonsim.resolve(strict=True); root=args.out.resolve(); root.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
    from test_medimg_19_26 import mini,rules
    from eonmedimage.vascular.dissection import Dissection
    from eonmedimage.exchange.dissection import export_dissection
    from eonmedimage.exchange.fsi_workflow import prepare_fsi
    import meshio
    d=mini()
    # Proximal false lumen cap: one physical TL inlet; no nonzero inlet
    # condition on the flap rim between two disconnected openings.
    cap=d.false_lumen.data&(np.indices(d.false_lumen.shape)[2]==0)
    d=Dissection(d.true_lumen,d.false_lumen.with_data(d.false_lumen.data&~cap),
                 d.flap,d.tears,d.wall.with_data(d.wall.data|cap))
    ports=rules(); ports[0]={**ports[0],'labels':[1]}
    bundle=export_dissection(root/'anatomy',d)
    # Smoothly start both periodic loads from zero. Explicit true-lumen
    # rectangular cross section in metres; the profile vanishes at its rim.
    # Small loads are deliberate for short verification, not patient physiology.
    physics={'dt':.001,'steps':4,'density':1060.,'viscosity':.004,'solid_density':1100.,
             'young':100000.,'poisson':.3,'pressure':0.,'pressure_time':{'amplitude':1.,'period':.016},
             'inlet':{'tag':1,'flow_rate':{'mean':0.,'amplitude':2e-9,'period':.016,'axis':2,
                       'lower':[.00025,.00025,-.00025],'upper':[.00175,.00275,-.00025]}},
             'output_interval':1}
    spec={'reviewed':True,'boundary_rules':ports,'mesher':'voxel','physics':physics,
          'smoothing':{'iterations':2,'max_label_volume_change':.1}}
    case=prepare_fsi(bundle,spec,root/'case')
    cfg=json.loads((case/'case.yaml').read_text())
    results=[]; fields=[]
    for steps in (4,8,16):
        cfg['fsi']['steps']=steps; cfg['fsi']['dt']=.004/steps
        cfg['output']=f'results/n{steps}.vtu'
        cfgpath=case/f'case_n{steps}.yaml'; cfgpath.write_text(json.dumps(cfg,indent=2))
        with (root/f'solver_n{steps}.log').open('w') as log:
            proc=subprocess.run([str(exe),'-case',str(cfgpath)],cwd=case,stdout=log,stderr=subprocess.STDOUT,timeout=300)
        if proc.returncode:
            print((root/f'solver_n{steps}.log').read_text(encoding='utf-8',errors='replace')[-12000:],flush=True)
            raise RuntimeError(f'EONSim returned {proc.returncode} on n{steps}')
        with (case/'results'/f'n{steps}.csv').open(newline='') as f: rows=list(csv.DictReader(f))
        if [int(row['step']) for row in rows]!=list(range(1,steps+1)) or not np.isclose(float(rows[-1]['time']),.004):
            raise ValueError('incomplete accepted time steps')
        if any(not all(np.isfinite(float(v)) for v in row.values()) for row in rows): raise ValueError('nonfinite history')
        maxr=max(float(row['residual']) for row in rows)
        jmin=min(float(row[k]) for row in rows for k in ('endpoint_min_fluid_j','endpoint_min_solid_j'))
        if maxr>1e-7 or jmin<=0: raise ValueError('nonzero load solver gate failed')
        fluid=meshio.read(case/'results'/f'n{steps}_step{steps}.vtu')
        solid=meshio.read(case/'results'/f'n{steps}_step{steps}_solid.vtu')
        u=np.asarray(fluid.point_data['velocity']); d=np.asarray(solid.point_data['displacement'])
        if not np.isfinite(u).all() or not np.isfinite(d).all() or np.max(abs(u))<=1e-12 or np.max(abs(d))<=1e-15:
            raise ValueError('nontrivial finite coupled fields required')
        fields.append((u,d))
        results.append({'steps':steps,'dt_s':.004/steps,'max_residual':maxr,'min_endpoint_j':jmin,
                        'peak_velocity_m_s':float(np.linalg.norm(u,axis=1).max()),
                        'peak_displacement_m':float(np.linalg.norm(d,axis=1).max()),
                        'max_stage_mass_residual_m3_s':max(abs(float(row['stage_mass_residual'])) for row in rows)})
        print('LOADED_CASE',json.dumps(results[-1]),flush=True)
    # Same mesh and node order, field refinement comparison, report differences
    # separately. This does not establish an observed asymptotic order.
    differences={}
    for index,name in enumerate(('velocity','displacement')):
        a,b,c=(f[index] for f in fields); scale=max(np.linalg.norm(c),1e-30)
        coarse=float(np.linalg.norm(a-b)/scale); fine=float(np.linalg.norm(b-c)/scale)
        differences[name]={'coarse_medium':coarse,'medium_fine':fine}
        if fine>max(coarse*1.2,1e-5): raise ValueError('time refinement difference increased for '+name)
    receipt={'scope':'short nonzero synthetic FSI refinement, no patient validation','solver_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
             'cases':results,'field_refinement':differences,'accepted':True}
    (root/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__': main()
