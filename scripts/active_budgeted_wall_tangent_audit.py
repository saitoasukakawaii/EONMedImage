"""Try the existing nonlinear recovery with a velocity-budgeted wall predictor."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from active_ale_projection_audit import verify
from active_state_chart_audit import source_chart
from active_evidence_review import _inventory,_json
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.ale_kinematic_projection import laplace_extension
from eonmedimage.exchange.budgeted_wall_tangent import chart_budgeted_tangent
from eonmedimage.exchange.nonlinear_joint_projection import correct_joint_candidate

SCHEMA="eonmedimage.retained-budgeted-wall-tangent"
PREVIOUS_SCHEMA="eonmedimage.retained-nonlinear-joint-projection"
PREVIOUS_ANCHOR="49ab1bc6d67b662e849ef16675a26ac5aad9b24a99e45f7ded2cf5a654af8c4b"
AMPLITUDE=1e-5
ARMS=tuple(s+"_"+a for s in ("full","half") for a in ("plus","minus"))


def run(retained,previous,destination):
    retained,previous=map(lambda p:Path(p).resolve(),(retained,previous))
    inputs=(retained,previous)
    before=[_inventory(p) for p in inputs]
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or any(dest.resolve().is_relative_to(p) for p in inputs):
        raise ValueError("new budgeted tangent output outside retained evidence required")
    prior,projection=retained/"prior",retained/"projection"
    anchor=_json(retained/"projection-preparation.json")["projection_manifest_sha256"]
    old=verify(prior,projection,anchor)
    chart,_,a,d,evidence=source_chart(prior)
    if old["source_generation_files"]!=evidence["generation_files"]:
        raise ValueError("retained source generation mismatch")
    root=previous/"nonlinear-joint"
    files=_inventory(root)
    manifest,baseline=_json(root/"manifest.json"),_json(root/"report.json")
    if (set(files)!={"manifest.json","report.json","operands.npz"}
            or files["manifest.json"]!=PREVIOUS_ANCHOR
            or manifest!={"schema":PREVIOUS_SCHEMA,"version":1,
                          "files":{k:v for k,v in files.items() if k!="manifest.json"}}
            or baseline.get("schema")!=PREVIOUS_SCHEMA or baseline.get("version")!=1
            or baseline.get("projection_manifest_sha256")!=anchor
            or baseline.get("source_generation_files")!=evidence["generation_files"]
            or baseline.get("source_unchanged") is not True
            or baseline.get("native_checkpoint_modified") is not False
            or baseline.get("native_dae_qualified") is not False
            or baseline.get("finite_compatible_arms")!=0
            or set(baseline.get("cases",{}))!=set(ARMS)
            or _json(previous/"nonlinear-joint-receipt.json")!={**baseline,"manifest_sha256":PREVIOUS_ANCHOR}):
        raise ValueError("pinned rejected nonlinear evidence mismatch")
    for key in ARMS:
        row=baseline["cases"][key]
        if (row["state"]!="REJECTED_NONLINEAR_CANDIDATE"
                or row["reason"]!="predictor exceeds reviewed length or velocity budget"
                or row["finite_candidate_qualified"] is not False):
            raise ValueError("unexpected retained nonlinear rejection")
    with np.load(root/"operands.npz",allow_pickle=False) as data:
        if set(data.files)!={"wall_tangent","velocity_derivative_s_inv"}:
            raise ValueError("rejected nonlinear evidence supplied finite operands")
        old_rate=float(np.linalg.norm(data["velocity_derivative_s_inv"]))
    cfg=_json(prior/"active-evidence/ale/case.yaml")["fsi"]
    if cfg.get("mesh_elasticity_poisson") is not None:
        raise ValueError("only reference absolute Laplace law reviewed")
    ext=laplace_extension(chart)
    with np.load(projection/"operands.npz",allow_pickle=False) as data:
        raw=data["solid_history_direction"].copy()
    tangent,pair=chart_budgeted_tangent(chart,a,d,ext,raw,AMPLITUDE)
    cases,arrays={},{}
    if pair is not None:
        wall,dv=pair
        arrays["wall_tangent"]=wall
        arrays["velocity_derivative_s_inv"]=dv
    # Same selected unit direction at both amplitudes and signs.
    for scale,eps in (("full",AMPLITUDE),("half",AMPLITUDE/2)):
        for name,sign in (("plus",1.),("minus",-1.)):
            key=scale+"_"+name
            if pair is None:
                cases[key]={"state":"NO_BUDGETED_LINEAR_PREDICTOR",
                            "reason":tangent["state"],"finite_candidate_qualified":False}
                continue
            report,result=correct_joint_candidate(chart,a,d,ext,wall,dv,sign*eps,
                                                   cfg["density"],cfg["solid_density"])
            cases[key]=report
            if result is not None:
                physical,displacement,increment=result
                arrays[key+"_physical"]=physical
                arrays[key+"_solid_displacement"]=displacement
                arrays[key+"_geometry_increment"]=increment
    if [_inventory(p) for p in inputs]!=before:
        raise ValueError("retained evidence changed")
    report={"schema":SCHEMA,"version":1,"projection_manifest_sha256":anchor,
            "previous_nonlinear_manifest_sha256":PREVIOUS_ANCHOR,
            "source_generation_files":evidence["generation_files"],
            "previous_velocity_rate_s_inv":old_rate,
            "budgeted_predictor":tangent,"cases":cases,
            "finite_compatible_arms":sum(c["finite_candidate_qualified"] for c in cases.values()),
            "source_unchanged":True,"native_checkpoint_modified":False,"native_dae_qualified":False,
            "scope":"same-amplitude bounded direction selection and strict detached finite recovery"}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".budgeted-wall-",dir=dest.parent) as tmp:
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
    for name in ("retained","previous","destination"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.retained,args.previous,args.destination),indent=2,allow_nan=False))
