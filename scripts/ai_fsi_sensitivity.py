"""New paired native FSI experiment: one explicitly changed synthetic tear voxel.

Both runs use one common intensity image, the same solver and physics, and
separately reviewed synthetic labels. This is not patient data or AI accuracy.
"""
import argparse,json
from pathlib import Path
import sys
import numpy as np
from eonmedimage.ai_pipeline import ModelSpec,write_evidence,review
from eonmedimage.ai_pipeline.anatomy import prepare_reviewed_fsi
from eonmedimage.ai_pipeline.solver_qualification import qualify_fsi
from eonmedimage.ai_pipeline.fsi_sensitivity import compare_fsi_variants
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.vascular.dissection import Dissection,Tear

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--solver",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    args=p.parse_args(); exe=args.solver.resolve(strict=True)
    root=args.out.absolute(); root.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tests"))
    from test_medimg_19_26 import mini,rules
    original=mini()
    cap=original.false_lumen.data&(np.indices(original.false_lumen.shape)[2]==0)
    d=Dissection(original.true_lumen,original.false_lumen.with_data(original.false_lumen.data&~cap),
                 original.flap,original.tears,original.wall.with_data(original.wall.data|cap))
    a=d.tears[0].mask.data.copy()
    changed=(4,4,2)
    if not d.flap.data[changed] or a[changed]: raise ValueError("fixture identity changed")
    a[changed]=True
    flap=d.flap.data.copy(); flap[changed]=False
    variant=Dissection(d.true_lumen,d.false_lumen,d.flap.with_data(flap),
                       (Tear(d.tears[0].name,d.tears[0].mask.with_data(a)),d.tears[1]),d.wall)
    ids={"true_lumen":1,"false_lumen":2,"flap":3,"wall":4}
    for k,tear in enumerate(d.tears,5): ids["tear:"+tear.name]=k
    def array(anatomy):
        raw=np.zeros(anatomy.true_lumen.shape,np.uint8)
        for k,i in ids.items():
            m=next(t.mask for t in anatomy.tears if t.name==k[5:]) if k.startswith("tear:") else getattr(anatomy,k)
            raw[m.data]=i
        return raw
    baseline=array(d); alternate=array(variant)
    if np.count_nonzero(baseline!=alternate)!=1: raise ValueError("expected exactly one modified voxel")
    source=d.true_lumen.with_data(baseline.astype(np.int16)*100,"intensity")
    spec=ModelSpec("synthetic-fixture","reviewed-tear-perturbation","1","0"*64,"CT_BODY",tuple(ids.values()),tuple(ids.values()))
    ports=rules(); ports[0]={**ports[0],"labels":[1]}
    period=.008
    samples=[[0.,0.],[.002,1.0e-9],[.004,.5e-9],[.006,1.0e-9]]
    pressure=[[0.,0.],[.002,.6],[.004,.3],[.006,.6]]
    physics={"dt":period/16,"steps":16,"density":1060.,"viscosity":.004,"solid_density":1100.,
             "young":1e5,"poisson":.3,"pressure":0.,"pressure_time":{"period":period,"offset_samples":pressure},
             "inlet":{"tag":1,"flow_rate":{"period":period,"samples":samples,"axis":2,
                       "lower":[.00025,.00025,-.00025],"upper":[.00175,.00275,-.00025]}},"output_interval":1}
    fsi={"reviewed":True,"boundary_rules":ports,"mesher":"voxel","physics":physics}
    gates={"max_mass_m3_s":1e-11,"max_inlet_error_m3_s":1e-11,"max_residual":1e-7}
    entries={}
    for name,raw in (("baseline",baseline),("enlarged_tear",alternate)):
        folder=root/name; folder.mkdir()
        pred=source.with_data(raw,"label")
        receipt=review(source,pred,spec,approved=True)
        evidence=write_evidence(folder/"evidence",source,pred,spec,receipt=receipt)
        handoff=prepare_reviewed_fsi(evidence,ids,fsi,folder/"handoff")
        q=qualify_fsi(evidence,handoff,exe,folder/"execution",solver_sha256=digest(exe),timeout_s=1200,**gates)
        if not q["audit"]["passed"]: raise ValueError("native variant numerical gate failed")
        entries[name]={"evidence":str(evidence),"handoff":str(handoff),"execution":str(folder/"execution")}
    report=compare_fsi_variants(entries["baseline"],{"enlarged_tear":entries["enlarged_tear"]},**gates)
    report["synthetic_perturbation"]={"changed_voxels":1,"voxel_volume_mm3":float(np.prod(source.spatial.spacing)),
                                      "original_tear_volume_mm3":float(d.tears[0].mask.data.sum()*np.prod(source.spatial.spacing)),
                                      "modified_tear_volume_mm3":float(variant.tears[0].mask.data.sum()*np.prod(source.spatial.spacing))}
    report["steps_per_case"]=16
    report["scope"]="two new native synthetic FSI runs; segmentation sensitivity only, not patient physiology or AI accuracy"
    dump_json(root/"receipt.json",report); print(json.dumps(report,allow_nan=False))
if __name__=="__main__": main()
