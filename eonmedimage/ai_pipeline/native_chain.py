"""Staged reviewed segmentation -> EONMesh -> EONSim native workflow.

Explicit reviewed evidence, mappings, physical specification and solver
identity are required. Preparation and execution are separate actions.
Completed native results are audited, never automatically repeated.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import tempfile

from ..exchange.bundle import digest,dump_json
from .native_pair import archive_pair
from .qualification import check_review_chain
from .solver_qualification import check_handoff

SCHEMA="eonmedimage.ai.native-chain.v1"


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file(): raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _pin(path,sha):
    if Path(path).is_symlink() or not Path(path).is_file() or not isinstance(sha,str) or not re.fullmatch(r"[0-9a-f]{64}",sha) or digest(path)!=sha:
        raise ValueError("pinned native-chain asset differs")


def _contract(spec):
    sha=digest(spec); d=_read(spec)
    fields={"schema","original","original_sha256","reviewed","reviewed_sha256","mapping","physics",
            "physics_sha256","solver","solver_sha256","gates","timeout_s","allow_disconnected_false_lumen"}
    if (set(d)!=fields or d["schema"]!=SCHEMA or not isinstance(d["mapping"],dict)
            or type(d["allow_disconnected_false_lumen"]) is not bool
            or type(d["timeout_s"]) is not int or not 1<=d["timeout_s"]<=86400
            or set(d["gates"])!={"max_mass_m3_s","max_inlet_error_m3_s","max_residual"}
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in d["gates"].values())
            or any(not Path(d[k]).is_absolute() for k in ("original","reviewed","physics","solver"))):
        raise ValueError("explicit reviewed native chain policy required")
    for key,name in (("original","manifest.json"),("reviewed","manifest.json")):
        _pin(Path(d[key])/name,d[key+"_sha256"])
    _pin(d["physics"],d["physics_sha256"]); _pin(d["solver"],d["solver_sha256"])
    edits=check_review_chain(d["original"],d["reviewed"])
    if _read(d["physics"]).get("reviewed") is not True: raise ValueError("explicit physical review required")
    if digest(spec)!=sha: raise ValueError("native chain spec changed")
    return {"schema":SCHEMA+".contract","spec":str(Path(spec).absolute()),"spec_sha256":sha,
            "policy":d,"review_edits":edits,"implementation_sha256":digest(Path(__file__))}


def create(spec,destination):
    c=_contract(spec); root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    for k in ("original","reviewed"):
        p=Path(c["policy"][k]).resolve()
        if root.resolve().is_relative_to(p) or p.is_relative_to(root.resolve()):
            raise ValueError("separate native chain workspace required")
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-chain-",dir=root.parent) as tmp:
        stage=Path(tmp)/"run"; stage.mkdir(); dump_json(stage/"contract.json",c)
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    return {"contract_sha256":digest(root/"contract.json"),"state":"REVIEWED_NOT_PREPARED"}


def _plan(root,sha):
    root=Path(root).absolute()
    if root.is_symlink() or digest(root/"contract.json")!=sha: raise ValueError("native chain contract identity differs")
    c=_read(root/"contract.json")
    if c!=_contract(c["spec"]): raise ValueError("frozen source or physical inputs changed")
    return root,c


def _prepared(root,d):
    from ..exchange.run_prepared import verify_prepared
    h=check_handoff(d["reviewed"],root/"handoff")
    if (h["scope"]!="PREPARED_NOT_SOLVED" or h["mapping"]!=d["mapping"]
            or h.get("allow_disconnected_false_lumen",False)!=d["allow_disconnected_false_lumen"]):
        raise ValueError("handoff mapping differs")
    case=root/"handoff/case"
    q=_read(case/"qualification.json")
    if q["input_spec"]!=_read(d["physics"]): raise ValueError("prepared physics differs")
    verify_prepared(case)
    return {"handoff_sha256":digest(root/"handoff/ai_handoff.json"),
            "mesh_sha256":digest(case/"mesh/manifest.json"),"case_sha256":digest(case/"case.yaml")}


def _solved(root,d):
    from .fsi_sensitivity import _read_case
    r=_read_case({"evidence":d["reviewed"],"handoff":str(root/"handoff"),"execution":str(root/"execution")},d["gates"])
    if r["solver"]!=d["solver_sha256"]: raise ValueError("native solver identity differs")
    return {"history_sha256":r["history_sha256"],"solver_sha256":r["solver"],"metrics":r["metrics"],
            "execution_receipt_sha256":digest(root/"execution/qualification.json")}


def _state(root,c,sha):
    d=c["policy"]
    result={"contract_sha256":sha,"state":"REVIEWED_NOT_PREPARED"}
    if (root/"handoff").exists():
        result.update(_prepared(root,d)); result["state"]="PREPARED_NOT_SOLVED"
    if (root/"execution").exists():
        if "mesh_sha256" not in result: raise ValueError("execution without prepared case")
        result.update(_solved(root,d)); result["state"]="NUMERICAL_GATES_CHECKED"
    saved=root/"final.json"
    if saved.exists() and _read(saved)!=result: raise ValueError("native final receipt differs")
    return result


def status(root,sha):
    root,c=_plan(root,sha)
    if (root/"RUNNING.lock").exists(): return {"state":"LOCKED"}
    return _state(root,c,sha)


def advance(root,sha,stage):
    root,c=_plan(root,sha); d=c["policy"]
    if stage not in ("prepare","solve"): raise ValueError("explicit native stage required")
    lock=root/"RUNNING.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        before=_state(root,c,sha)
        if stage=="prepare" and before["state"]=="REVIEWED_NOT_PREPARED":
            from .anatomy import prepare_reviewed_fsi
            prepare_reviewed_fsi(d["reviewed"],d["mapping"],_read(d["physics"]),root/"handoff",
                                 allow_disconnected_false_lumen=d["allow_disconnected_false_lumen"])
        elif stage=="solve":
            if before["state"]=="REVIEWED_NOT_PREPARED": raise ValueError("prepare and inspect geometry first")
            if before["state"]=="PREPARED_NOT_SOLVED":
                from .solver_qualification import qualify_fsi
                qualify_fsi(d["reviewed"],root/"handoff",d["solver"],root/"execution",
                            solver_sha256=d["solver_sha256"],timeout_s=d["timeout_s"],**d["gates"])
        result=_state(root,c,sha)
        if result["state"]=="NUMERICAL_GATES_CHECKED" and not (root/"final.json").exists():
            archive_pair(root/"final.json",result)
        return result
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__); sub=q.add_subparsers(dest="command",required=True)
    a=sub.add_parser("init"); a.add_argument("spec"); a.add_argument("output")
    for k in ("prepare","solve","status"):
        a=sub.add_parser(k); a.add_argument("root"); a.add_argument("sha256")
    a=q.parse_args(argv)
    r=create(a.spec,a.output) if a.command=="init" else status(a.root,a.sha256) if a.command=="status" else advance(a.root,a.sha256,a.command)
    print(json.dumps(r,allow_nan=False)); return 0


if __name__=="__main__":
    raise SystemExit(main())
