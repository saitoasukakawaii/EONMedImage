"""New synthetic end-to-end label-to-native-FSI qualification.

A known phantom encodes explicit label semantics; this is not a medical AI
accuracy experiment. Uses a different 12 ms nonzero pulse and 24 steps.
No actual patient settings are inferred or reused.
"""
import argparse,json
from pathlib import Path
import sys
import numpy as np
from eonmedimage.ai_pipeline import ModelSpec,Registry,write_evidence,review
from eonmedimage.ai_pipeline.anatomy import prepare_reviewed_fsi
from eonmedimage.ai_pipeline.solver_qualification import qualify_fsi,check_handoff
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.vascular.dissection import Dissection

def main():
    p=argparse.ArgumentParser(); p.add_argument("--solver",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    root=args.out.absolute(); root.mkdir(parents=True,exist_ok=False)
    exe=args.solver.resolve(strict=True)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tests"))
    from test_medimg_19_26 import mini,rules
    d=mini()
    cap=d.false_lumen.data&(np.indices(d.false_lumen.shape)[2]==0)
    d=Dissection(d.true_lumen,d.false_lumen.with_data(d.false_lumen.data&~cap),d.flap,d.tears,d.wall.with_data(d.wall.data|cap))
    ids={"true_lumen":1,"false_lumen":2,"flap":3,"wall":4}
    raw=np.zeros(d.true_lumen.shape,np.uint8)
    for name,k in ids.items(): raw[getattr(d,name).data]=k
    for k,tear in enumerate(d.tears,5):
        ids["tear:"+tear.name]=k; raw[tear.mask.data]=k
    image=d.true_lumen.with_data(raw.astype(np.int16)*100,"intensity")
    truth=image.with_data(raw,"label")
    # Known synthetic fixture transform, NOT an actual pretrained AI model.
    spec=ModelSpec("synthetic-fixture","known-coded-phantom","1","0"*64,"CT_BODY",tuple(ids.values()),tuple(ids.values()))
    reg=Registry()
    reg.register("synthetic-fixture",lambda v,s,device:v.with_data((v.data//100).astype(np.uint8),"label"))
    pred=reg.run(image,spec)
    receipt=review(image,pred,spec,approved=True,ground_truth=truth,min_dice=1.)
    evidence=write_evidence(root/"evidence",image,pred,spec,ground_truth=truth,min_dice=1.,receipt=receipt)
    ports=rules(); ports[0]={**ports[0],"labels":[1]}
    period=.012
    samples=[[0.,0.],[.003,1.5e-9],[.006,.75e-9],[.009,1.5e-9]]
    pressure=[[0.,0.],[.003,.8],[.006,.4],[.009,.8]]
    physics={"dt":period/24,"steps":24,"density":1060.,"viscosity":.004,"solid_density":1100.,
             "young":1e5,"poisson":.3,"pressure":0.,"pressure_time":{"period":period,"offset_samples":pressure},
             "inlet":{"tag":1,"flow_rate":{"period":period,"samples":samples,"axis":2,
                        "lower":[.00025,.00025,-.00025],"upper":[.00175,.00275,-.00025]}},"output_interval":1}
    fsi={"reviewed":True,"boundary_rules":ports,"mesher":"tetgen","tetgen":{"max_volume_mm3":.05,"min_mean_ratio":.005},
         "physics":physics,"smoothing":{"iterations":2,"max_label_volume_change":.1}}
    handoff=prepare_reviewed_fsi(evidence,ids,fsi,root/"handoff")
    q=qualify_fsi(evidence,handoff,exe,root/"execution",solver_sha256=digest(exe),max_mass_m3_s=1e-11,
                  max_inlet_error_m3_s=1e-11,max_residual=1e-7,timeout_s=600)
    check_handoff(evidence,handoff)
    if not q["audit"]["passed"]: raise ValueError("independent FSI gate failed")
    import meshio
    case=root/"execution/case/results"
    velocity=meshio.read(case/"fsi_step6.vtu").point_data["velocity"]
    displacement=meshio.read(case/"fsi_step6_solid.vtu").point_data["displacement"]
    if not np.isfinite(velocity).all() or not np.isfinite(displacement).all() or np.max(abs(velocity))<=1e-12 or np.max(abs(displacement))<=1e-15:
        raise ValueError("nontrivial finite coupled fields required")
    report={"scope":"new synthetic coded-label to actual native solver; not pretrained model or clinical accuracy",
            "period_s":period,"steps":24,"peak_step6_displacement_m":float(np.linalg.norm(displacement,axis=1).max()),
            "audit":q["audit"],"state":q["state"],"solver_sha256":digest(exe)}
    dump_json(root/"receipt.json",report); print(json.dumps(report,allow_nan=False))
if __name__=="__main__": main()
