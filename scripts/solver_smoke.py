"""New three-repository synthetic smoke test; no automatic patient case construction."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--eonsim',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--timeout',type=int,default=300)
    args=p.parse_args()
    exe=args.eonsim.resolve(strict=True); root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    # Use the new small analytical image fixture, never a previously qualified large case.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
    from test_medimg_19_26 import mini,rules
    from eonmedimage.vascular.tetmesh import tetrahedralize,smooth_interfaces,export_tet_reference
    from eonmesh.bundle import build,check
    from eonmesh.topology import audit_bundle
    mesh=tetrahedralize(mini()); mesh,quality=smooth_interfaces(mesh,iterations=2,max_label_volume_change=.1)
    export_tet_reference(mesh,rules(),root/'mesh.npz')
    recipe={'version':1,'units':'mm','geometry':{'type':'labelled_tet','path':'mesh.npz'},'quality':{'min_mean_ratio':.05}}
    (root/'recipe.json').write_text(json.dumps(recipe))
    case=root/'bundle'; report=build(root/'recipe.json',case)
    if check(case)!=report or not audit_bundle(case)['strict_pass']: raise ValueError('mesh verification failed')
    cfg=json.loads((case/'eonsim.json').read_text())
    cfg['output']='smoke.vtu'
    # Homogeneous initial/boundary state: tests ingestion and accepted time
    # advancement, not accuracy under nonzero loads. Physics explicitly synthetic.
    cfg['fsi'].update({'dt':.001,'steps':2,'density':1060.,'viscosity':.004,
                        'solid_density':1100.,'young':100000.,'poisson':.3,
                        'pressure':0.,'inlet':{'tag':1,'value':[0.,0.,0.]},
                        'output_interval':1})
    cfg['solver']={'relative_tolerance':1e-8,'absolute_tolerance':1e-10,'maximum_iterations':30}
    (case/'case.yaml').write_text(json.dumps(cfg,indent=2))
    with (root/'solver.log').open('w') as log:
        subprocess.run([str(exe),'-case',str(case/'case.yaml')],cwd=case,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=args.timeout)
    # Solver outputs must be readable, finite, and contain both time levels.
    import meshio
    with (case/'smoke.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if [int(row['step']) for row in rows]!=[1,2] or not np.allclose([float(row['time']) for row in rows],[.001,.002],rtol=0,atol=1e-12):
        raise ValueError('solver did not accept both requested steps')
    for row in rows:
        if not all(np.isfinite(float(value)) for value in row.values()):
            raise ValueError('nonfinite solver history')
        if max(abs(float(row[k])-1) for k in ('endpoint_min_fluid_j','endpoint_min_solid_j'))>1e-8:
            raise ValueError('homogeneous reference unexpectedly deformed')
        if abs(float(row['residual']))>1e-8: raise ValueError('accepted residual exceeds smoke tolerance')
    outputs=[case/f'smoke_step{i}{suffix}.vtu' for i in (1,2) for suffix in ('','_solid')]
    if not all(x.is_file() for x in outputs): raise ValueError('missing accepted-step fluid/solid fields')
    for out in outputs:
        m=meshio.read(out)
        if not len(m.points) or not np.isfinite(m.points).all() or any(not np.isfinite(v).all() for v in m.point_data.values()):
            raise ValueError('invalid solver field output')
    evidence={'scope':'homogeneous synthetic integration smoke only','solver_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
              'mesh_tetrahedra':report['tetrahedra'],'interface_nodes':report['interface_nodes'],
              'solver_return_code':0,'accepted_steps':[1,2],'max_residual':max(float(row['residual']) for row in rows),'vtu_files':[p.name for p in outputs],
              'note':'does not establish nonzero-load FSI accuracy or patient validation'}
    (root/'receipt.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(evidence,indent=2))


if __name__=='__main__': main()
