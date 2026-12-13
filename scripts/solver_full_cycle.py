"""New complete accelerated synthetic pulse on a protected TetGen dissection PLC.

No patient-specific pressure, wall properties or clinical qualification.
Use a new geometry/mesher/load/duration, not the prior quarter-cycle case.
"""
import argparse,csv,json
from pathlib import Path
import sys,subprocess
import numpy as np
from eonmedimage.exchange.bundle import digest
from eonmedimage.exchange.run_prepared import run_prepared


def main():
    p=argparse.ArgumentParser(); p.add_argument('--eonsim',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    root=a.out.resolve(); root.mkdir(parents=True,exist_ok=False); exe=a.eonsim.resolve(strict=True)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
    from test_medimg_19_26 import mini,rules
    from eonmedimage.vascular.dissection import Dissection
    from eonmedimage.exchange.dissection import export_dissection
    from eonmedimage.exchange.fsi_workflow import prepare_fsi
    from eonmedimage.hemodynamics.flow import cycle_volume
    d=mini(); cap=d.false_lumen.data&(np.indices(d.false_lumen.shape)[2]==0)
    d=Dissection(d.true_lumen,d.false_lumen.with_data(d.false_lumen.data&~cap),d.flap,d.tears,d.wall.with_data(d.wall.data|cap))
    ports=rules(); ports[0]={**ports[0],'labels':[1]}
    bundle=export_dissection(root/'anatomy',d)
    period=.016
    samples=[[0.,0.],[.004,2e-9],[.008,1e-9],[.012,2e-9]]
    pressure=[[0.,0.],[.004,1.],[.008,.5],[.012,1.]]
    physics={'dt':period/32,'steps':32,'density':1060.,'viscosity':.004,'solid_density':1100.,
             'young':1e5,'poisson':.3,'pressure':0.,'pressure_time':{'period':period,'offset_samples':pressure},
             'inlet':{'tag':1,'flow_rate':{'period':period,'samples':samples,'axis':2,
                      'lower':[.00025,.00025,-.00025],'upper':[.00175,.00275,-.00025]}},'output_interval':1}
    spec={'reviewed':True,'boundary_rules':ports,'mesher':'tetgen','tetgen':{'max_volume_mm3':.05,'min_mean_ratio':.005},
          'physics':physics,'smoothing':{'iterations':2,'max_label_volume_change':.1}}
    case=prepare_fsi(bundle,spec,root/'case')
    try:
        receipt=run_prepared(case,exe,timeout_s=600)
    except Exception:
        log=case/'results/solver.log'
        if log.exists(): print(log.read_text(errors='replace')[-16000:],flush=True)
        raise
    with (case/'results/fsi.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    def arr(k): return np.array([float(r[k]) for r in rows])
    time=arr('time'); q=arr('endpoint_inlet_flow'); target=arr('target_endpoint_flow')
    residual=arr('stage_mass_residual')
    independent=arr('stage_inlet_flow')-arr('stage_outlet_flow')-arr('stage_wall_flux')
    expected=np.interp(time,[x[0] for x in samples]+[period],[x[1] for x in samples]+[0.])
    if not np.allclose(target,expected,rtol=1e-9,atol=1e-15): raise ValueError('native target differs from reviewed waveform')
    if max(abs(q-target))>1e-11 or max(abs(independent-residual))>1e-14 or max(abs(independent))>1e-11:
        raise ValueError('inlet or independent conservation gate failed')
    minj=min(arr('endpoint_min_fluid_j').min(),arr('endpoint_min_solid_j').min())
    if minj<=0 or arr('residual').max()>1e-7: raise ValueError('solver residual/Jacobian gate failed')
    import meshio
    u=meshio.read(case/'results/fsi_step8.vtu').point_data['velocity']
    disp=meshio.read(case/'results/fsi_step8_solid.vtu').point_data['displacement']
    if not np.isfinite(u).all() or not np.isfinite(disp).all() or np.max(abs(u))<=1e-12 or np.max(abs(disp))<=1e-15:
        raise ValueError('nontrivial finite coupled fields required')
    # Trapezoid over a full period including the prescribed zero initial flux.
    integrated=float(np.sum(np.diff(np.r_[0.,time])*(np.r_[0.,q][:-1]+np.r_[0.,q][1:])/2))
    reference=cycle_volume([x[0] for x in samples],[x[1] for x in samples],period)
    if abs(integrated-reference)>max(1e-14,.01*abs(reference)): raise ValueError('cycle inlet volume gate failed')
    qa=json.loads((case/'qualification.json').read_text())
    result={'scope':'complete accelerated synthetic nonzero pulse on actual TetGen mesh; not patient cardiac-cycle validation',
            'accepted_steps':receipt['accepted_steps'],'period_s':period,'mesh_tetrahedra':qa['mesh_quality']['tetrahedra'],
            'interface_nodes':qa['mesh_quality']['interface_nodes'],'min_endpoint_j':float(minj),
            'max_residual':float(arr('residual').max()),'max_inlet_error_m3_s':float(max(abs(q-target))),
            'independent_stage_mass_residual_m3_s':float(max(abs(independent))),
            'cycle_inlet_m3':integrated,'reference_cycle_inlet_m3':reference,
            'peak_step8_displacement_m':float(np.linalg.norm(disp,axis=1).max()),'solver_sha256':digest(exe)}
    (root/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
