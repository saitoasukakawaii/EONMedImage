"""Audit detached nonlinear compatibility on the retained synthetic ALE source."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from active_ale_projection_audit import verify
from active_state_chart_audit import source_chart
from active_evidence_review import _inventory, _json
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.ale_kinematic_projection import laplace_extension
from eonmedimage.exchange.joint_kinematic_tangent import chart_tangent
from eonmedimage.exchange.nonlinear_joint_projection import correct_joint_candidate

SCHEMA="eonmedimage.retained-nonlinear-joint-projection"
AMPLITUDE=1e-5


def run(retained,destination):
    retained=Path(retained).resolve()
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(retained):
        raise ValueError("new nonlinear diagnostic output outside retained source required")
    before=_inventory(retained)
    prior,projection=retained/"prior",retained/"projection"
    anchor=_json(retained/"projection-preparation.json")["projection_manifest_sha256"]
    old=verify(prior,projection,anchor)
    chart,_,a,d,evidence=source_chart(prior)
    if old["source_generation_files"]!=evidence["generation_files"]:
        raise ValueError("retained source generation mismatch")
    cfg=_json(prior/"active-evidence/ale/case.yaml")["fsi"]
    if cfg.get("mesh_elasticity_poisson") is not None:
        raise ValueError("only reference absolute Laplace law reviewed")
    ext=laplace_extension(chart)
    with np.load(projection/"operands.npz",allow_pickle=False) as data:
        raw=data["solid_history_direction"].copy()
    tangent,pair=chart_tangent(chart,a,d,ext,raw)
    cases,arrays={},{}
    if pair is not None:
        wall,dv=pair
        arrays["wall_tangent"]=wall
        arrays["velocity_derivative_s_inv"]=dv
    for scale,eps in (("full",AMPLITUDE),("half",AMPLITUDE/2)):
        for name,sign in (("plus",1.),("minus",-1.)):
            key=scale+"_"+name
            if pair is None:
                cases[key]={"state":"NO_QUALIFIED_LINEAR_PREDICTOR",
                            "reason":tangent["state"],
                            "finite_candidate_qualified":False}
                continue
            report,result=correct_joint_candidate(chart,a,d,ext,wall,dv,sign*eps,
                                                   cfg["density"],cfg["solid_density"])
            cases[key]=report
            if result is not None:
                physical,displacement,increment=result
                arrays[key+"_physical"]=physical
                arrays[key+"_solid_displacement"]=displacement
                arrays[key+"_geometry_increment"]=increment
    if _inventory(retained)!=before:
        raise ValueError("retained evidence changed")
    report={"schema":SCHEMA,"version":1,
            "projection_manifest_sha256":anchor,
            "source_generation_files":evidence["generation_files"],
            "linear_predictor":tangent,"cases":cases,
            "finite_compatible_arms":sum(c["finite_candidate_qualified"] for c in cases.values()),
            "source_unchanged":True,"native_checkpoint_modified":False,
            "native_dae_qualified":False,
            "scope":"bounded detached nonlinear kinematics; no native pressure or momentum solve"}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nonlinear-joint-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        np.savez_compressed(stage/"operands.npz",**arrays)
        dump_json(stage/"report.json",report)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(stage)})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return {**report,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("retained",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.retained,args.destination),indent=2,allow_nan=False))
