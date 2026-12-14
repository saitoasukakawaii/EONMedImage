"""Frozen one-factor synthetic native study. Preparation/review never solve.

Keep the previous accepted fixture unchanged. Axial refinement preserves
the polygonal cross-section and the exact 1D source; it is not isotropic
mesh convergence. Only explicit operator step commands can run a new arm.
"""
import argparse
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from active_cycle_resume import fixture_identity
from active_evidence_review import _inventory, _check_inputs, _json, verify
from eonmedimage.exchange.bundle import digest, dump_json

SCHEMA="eonmedimage.matched-active-study"
ARMS={
    "baseline":("baseline",1.),
    "stiffness-half":("stiffness",.5),
    "stiffness-double":("stiffness",2.),
    "damping-half":("damping",.5),
    "damping-double":("damping",2.),
    "time-coarse":("time",2.),
    "time-fine":("time",.5),
    "axial-fine":("axial",.5),
    "axial-finer":("axial",.25),
}
SHA=re.compile(r"[0-9a-f]{64}\Z")
TERMINAL={"PERIODIC_CONVERGED","BUDGET_EXHAUSTED_NOT_CONVERGED"}


def contrast(fixture,spec,recipe,name):
    f,s,g=copy.deepcopy(fixture),copy.deepcopy(spec),copy.deepcopy(recipe)
    kind,factor=ARMS[name]
    if kind=="stiffness":
        f["circumferential_support"]["stiffness_pa_m"]*=factor
    elif kind=="damping":
        f["circumferential_support"]["damping_pa_s_m"]*=factor
    elif kind=="time":
        phases=f["phases"]/factor
        if not phases.is_integer() or not 64<=phases<=512 or int(phases)%4:
            raise ValueError("unsupported reviewed phase grid")
        f["phases"]=int(phases)
        f["dt_s"]=f["period_s"]/f["phases"]
        s["physics"]["dt"]=f["dt_s"]
        s["physics"]["steps"]=f["cycles"]*f["phases"]+2
    elif kind=="axial":
        g["geometry"]["axial_size"]*=factor
    return f,s,g


def _base(root):
    f,_=fixture_identity(root)
    s=_json(root/"ale/reviewed-spec.json")
    g=_json(root/"mesh/recipe.json")
    support=f.get("circumferential_support")
    expected_geometry={"type":"tube","stations":[{"x":0,"radius":20,"thickness":3},
                      {"x":40,"radius":20,"thickness":3}],
                       "sectors":8,"radial_layers":3,"growth":2.,
                       "wall_layers":1,"axial_size":20.}
    if (g.get("units")!="mm" or g.get("geometry")!=expected_geometry
        or f.get("period_s")!=.8 or f.get("cycles")!=8 or f.get("phases")!=128
        or f["dt_s"]!=.8/128 or f["periodic_relative"]!=.001
        or f["stable_comparisons_required"]!=2 or not support
        or support.get("reviewed") is not True or support.get("axis")!=0
        or support.get("tag")!=14 or support.get("center_lps_m")!=[0.,0.,0.]
        or support.get("stiffness_pa_m")!=2000. or support.get("damping_pa_s_m")!=100.
        or support.get("max_abs_axial_rotation_rad")!=1e-5
        or s["physics"]["dt"]!=f["dt_s"] or s["physics"]["steps"]!=8*128+2):
        raise ValueError("expected exact reviewed eight-cycle circumferential baseline")
    return f,s,g


def _copy_inputs(src,dst):
    dst.mkdir()
    for name in ("mesh","ale","native"):
        _inventory(src/name)
        shutil.copytree(src/name,dst/name)
    for name in ("fixture.json","crosswalk.json"):
        if (src/name).is_symlink():
            raise ValueError("unsafe baseline input")
        shutil.copyfile(src/name,dst/name)
    _check_inputs(dst)


def _ports_equal(a,b):
    for x,y in zip(a["ports"],b["ports"]):
        if (x["tag"]!=y["tag"] or x["solid_end_tag"]!=y["solid_end_tag"]
            or x["normal_axis"]!=y["normal_axis"]
            or x["outward_normal_lps"]!=y["outward_normal_lps"]
            or x["plane_coordinate_m"]!=y["plane_coordinate_m"]
            or not np.allclose(x["pressure_center_lps_m"],y["pressure_center_lps_m"],rtol=0,atol=1e-12)
            or not math.isclose(x["pressure_area_m2"],y["pressure_area_m2"],rel_tol=1e-12,abs_tol=0)):
            raise ValueError("axial refinement changed cap geometry")
    if len(a["ports"])!=len(b["ports"]):
        raise ValueError("cap count changed")


def prepare(baseline,destination,binary_sha256,ranks=1):
    from eonmedimage.exchange.ale_ports import prepare_ale,verify_ale
    from eonmedimage.exchange.native_cardio1d import verify_native
    from eonmedimage.exchange.port_crosswalk import match_patch_geometry
    from eonmesh.bundle import build
    baseline,destination=Path(baseline).resolve(),Path(destination).absolute()
    if not isinstance(binary_sha256,str) or not SHA.fullmatch(binary_sha256) or type(ranks)!=int or not 1<=ranks<=128:
        raise ValueError("explicit native executable SHA-256 and ranks required")
    if destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(baseline):
        raise ValueError("new study directory outside baseline required")
    f,s,g=_base(baseline)
    before={n:_inventory(baseline/n) for n in ("mesh","ale","native")}
    source_files={n:digest(baseline/n) for n in ("fixture.json","crosswalk.json")}
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".medimg-study-",dir=destination.parent))
    try:
        inputs=stage/"inputs";inputs.mkdir()
        original=inputs/"baseline";_copy_inputs(baseline,original)
        original_ports=verify_ale(original/"mesh",original/"ale")
        original_native=verify_native(original/"native")
        arms={}
        for name,(kind,factor) in ARMS.items():
            root=inputs/name
            ff,ss,gg=contrast(f,s,g,name)
            if name!="baseline":
                root.mkdir()
                shutil.copytree(original/"native",root/"native")
                if kind=="axial":
                    tmp=stage/"recipe.json";dump_json(tmp,gg)
                    build(tmp,root/"mesh");tmp.unlink()
                else:
                    shutil.copytree(original/"mesh",root/"mesh")
                if kind in ("axial","time"):
                    prepare_ale(root/"mesh",ss,root/"ale")
                else:
                    shutil.copytree(original/"ale",root/"ale")
                report=verify_ale(root/"mesh",root/"ale")
                _ports_equal(original_ports,report)
                if kind=="axial":
                    cross=match_patch_geometry(original_native,[{
                        "patch_tag":p["tag"],"center_lps_m":p["pressure_center_lps_m"],
                        "outward_normal_lps":p["outward_normal_lps"],"area_m2":p["pressure_area_m2"]}
                        for p in report["ports"]],reviewed=True,relation="adjacent_coupled_domain",
                        position_tol_m=1e-8,area_relative_tol=.001,
                        pairs=[{"native_node":2,"mesh_tag":1}])
                    dump_json(root/"crosswalk.json",cross)
                else:
                    shutil.copyfile(original/"crosswalk.json",root/"crosswalk.json")
                ff["native_fsi_manifest_sha256"]=digest(root/"ale/manifest.json")
                ff["native_1d_manifest_sha256"]=digest(root/"native/manifest.json")
                ff["crosswalk_sha256"]=digest(root/"crosswalk.json")
                dump_json(root/"fixture.json",ff)
            fixture_identity(root)
            _check_inputs(root)
            if _inventory(root/"native")!=before["native"]:
                raise ValueError("1D discretization or input changed")
            if kind!="axial" and _inventory(root/"mesh")!=before["mesh"]:
                raise ValueError("nonspatial arm changed the original mesh")
            arms[name]={"factor":kind,"multiplier":factor,"files":_inventory(root)}
        if before!={n:_inventory(baseline/n) for n in before} or source_files!={n:digest(baseline/n) for n in source_files}:
            raise ValueError("baseline changed during preparation")
        plan={"schema":SCHEMA,"version":1,"binary_sha256":binary_sha256,
              "ranks":ranks,"arms":arms}
        dump_json(stage/"plan.json",plan)
        check_plan(stage)
        if destination.exists():raise FileExistsError(destination)
        stage.rename(destination)
        return {"plan_sha256":digest(destination/"plan.json"),"arms":list(ARMS),
                "state":"PREPARED_NOT_SOLVED"}
    finally:
        if stage.exists():shutil.rmtree(stage)


def check_plan(study,expected_sha=None):
    study=Path(study)
    if study.is_symlink() or {p.name for p in study.iterdir()}!={"inputs","plan.json"}:
        raise ValueError("unexpected study tree")
    path=study/"plan.json"
    if path.is_symlink() or expected_sha is not None and digest(path)!=expected_sha:
        raise ValueError("study plan hash mismatch")
    p=_json(path)
    if (set(p)!={"schema","version","binary_sha256","ranks","arms"} or p["schema"]!=SCHEMA
        or type(p["version"]) is not int or p["version"]!=1
        or not isinstance(p["binary_sha256"],str) or not SHA.fullmatch(p["binary_sha256"])
        or type(p["ranks"]) is not int or not 1<=p["ranks"]<=128
        or set(p["arms"])!=set(ARMS) or (study/"inputs").is_symlink()
        or {x.name for x in (study/"inputs").iterdir()}!=set(ARMS)):
        raise ValueError("invalid frozen study plan")
    base=study/"inputs/baseline"
    f,s,g=_base(base)
    base_mesh=_inventory(base/"mesh")
    base_native=_inventory(base/"native")
    from eonmedimage.exchange.ale_ports import verify_ale
    ports=verify_ale(base/"mesh",base/"ale")
    for name,(kind,factor) in ARMS.items():
        root=study/"inputs"/name;_check_inputs(root)
        if p["arms"][name]!={"factor":kind,"multiplier":factor,"files":_inventory(root)}:
            raise ValueError("frozen input or contrast mismatch: "+name)
        ff,ss,gg=contrast(f,s,g,name)
        for key,path in (("native_fsi_manifest_sha256","ale/manifest.json"),
                         ("native_1d_manifest_sha256","native/manifest.json"),
                         ("crosswalk_sha256","crosswalk.json")):
            ff[key]=digest(root/path)
        if (_json(root/"fixture.json")!=ff or _json(root/"ale/reviewed-spec.json")!=ss
            or _json(root/"mesh/recipe.json")!=gg or _inventory(root/"native")!=base_native
            or kind!="axial" and _inventory(root/"mesh")!=base_mesh
            or kind!="axial" and digest(root/"crosswalk.json")!=digest(base/"crosswalk.json")):
            raise ValueError("arm differs from frozen one-factor semantics: "+name)
        fixture_identity(root)
        _ports_equal(ports,verify_ale(root/"mesh",root/"ale"))
    return p


def verify_arm(study,plan,name,entry):
    entry=Path(entry)
    if entry.is_symlink() or {p.name for p in entry.iterdir()}!={"archive","identity.json"}:
        raise ValueError("incomplete arm evidence")
    archive=entry/"archive"
    source=study/"inputs"/name
    if _inventory(archive/"inputs")!=plan["arms"][name]["files"]:
        raise ValueError("archive input differs from frozen arm")
    identity_file=entry/"identity.json"
    if identity_file.is_symlink():raise ValueError("unsafe identity")
    identity=_json(identity_file)
    _,expected=fixture_identity(source)
    journal=_json(archive/"results/journal-source.json")
    if (identity.get("schema")!="eonmedimage.active-cycle-journal" or identity.get("version")!=1
        or identity.get("binary_sha256")!=plan["binary_sha256"] or identity.get("ranks")!=plan["ranks"]
        or any(identity.get(k)!=v for k,v in expected.items())
        or journal.get("identity_sha256")!=digest(identity_file)):
        raise ValueError("native binary/rank/journal identity mismatch")
    return verify(archive)


def step(study,output,name,exe,mpiexec="mpiexec",*,allow_baseline=False):
    """Advance at most one beat, or publish already completed journal evidence.

    No auto-resubmission, no rerunning a finished arm. Baseline is blocked
    unless explicitly requested after failing to recover its exact archive.
    """
    from active_cycle_resume import run,assess,assemble
    from active_cycle_audit import audit as audit_active
    from active_torsion_audit import audit as audit_torsion
    from active_evidence_review import archive
    study,output,exe=Path(study).resolve(),Path(output).resolve(),Path(exe).resolve()
    p=check_plan(study)
    if name not in ARMS or output.is_relative_to(study) or digest(exe)!=p["binary_sha256"]:
        raise ValueError("unknown arm, unsafe output or native executable mismatch")
    root=study/"inputs"/name
    finished=output/"evidence"/name
    if finished.exists() or finished.is_symlink():
        return {"state":"REUSED_VERIFIED_ARCHIVE",**verify_arm(study,p,name,finished)}
    work=output/"work"/name
    if name=="baseline" and not allow_baseline and not (work/"identity.json").exists():
        raise ValueError("recover exact prior baseline archive; explicit --allow-baseline required for a new baseline")
    if work.exists() and any(work.glob(".pending-*")):
        raise ValueError("unpublished attempt exists: diagnose before further execution")
    if (work/"identity.json").exists():
        ident=_json(work/"identity.json")
        if ident.get("binary_sha256")!=p["binary_sha256"] or ident.get("ranks")!=p["ranks"]:
            raise ValueError("existing journal runtime mismatch")
        status=assess(root,work)
    else:
        status={"state":"NEW"}
    if status["state"] not in TERMINAL:
        run(root,work,exe,p["ranks"],None,mpiexec)
        status=assess(root,work)
    if status["state"] not in TERMINAL:
        return status
    finished.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".medimg-arm-",dir=finished.parent) as tmp:
        stage=Path(tmp);assembled=stage/"assembled";package=stage/"package";package.mkdir()
        assemble(root,work,assembled)
        with contextlib.redirect_stdout(io.StringIO()):
            audit_active(root,assembled);audit_torsion(root,assembled)
            archive(root,assembled,package/"archive")
        shutil.copyfile(work/"identity.json",package/"identity.json")
        report=verify_arm(study,p,name,package)
        if finished.exists():raise FileExistsError(finished)
        package.rename(finished)
    return {"state":"PUBLISHED",**report}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    sub=a.add_subparsers(dest="cmd",required=True)
    b=sub.add_parser("prepare")
    b.add_argument("baseline",type=Path);b.add_argument("study",type=Path)
    b.add_argument("--binary-sha256",required=True);b.add_argument("--ranks",type=int,default=1)
    v=sub.add_parser("check");v.add_argument("study",type=Path);v.add_argument("--expected-sha256")
    s=sub.add_parser("step");s.add_argument("study",type=Path);s.add_argument("output",type=Path)
    s.add_argument("arm",choices=ARMS);s.add_argument("exe",type=Path)
    s.add_argument("--mpiexec",default="mpiexec");s.add_argument("--allow-baseline",action="store_true")
    args=a.parse_args()
    if args.cmd=="prepare":out=prepare(args.baseline,args.study,args.binary_sha256,args.ranks)
    elif args.cmd=="check":out=check_plan(args.study,args.expected_sha256)
    else:out=step(args.study,args.output,args.arm,args.exe,args.mpiexec,allow_baseline=args.allow_baseline)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
