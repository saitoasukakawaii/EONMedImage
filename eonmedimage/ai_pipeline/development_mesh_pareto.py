"""Development-only reviewed segmentation/native mesh Pareto screening.

Compare existing prepared alternatives; never change anatomy, generate a
mesh, run FSI, or select a clinical candidate. Ground truth is used for
development only. This is not a differentiable geometry loss.
"""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from ..exchange.bundle import digest
from .contracts import fingerprint
from .dataset import load_manifest
from .evidence import check_evidence
from .downstream_audit import _read_arm
from .native_pair import archive_pair,verify_archive

SCHEMA="eonmedimage.ai.development-mesh-pareto.v1"
OBJECTIVES=("min_dice","worst_mesh_ratio","tetrahedra","edit_voxels")


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file(): raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _pin(p,sha):
    if (not isinstance(sha,str) or not re.fullmatch(r"[0-9a-f]{64}",sha)
            or Path(p).is_symlink() or digest(p)!=sha):
        raise ValueError("candidate asset identity differs")


def _policy(spec):
    d=_read(spec)
    if (not isinstance(d,dict) or set(d)!={"schema","development_manifest","manifest_sha256","case_id",
             "baseline","candidates","gates"} or d["schema"]!=SCHEMA
            or not isinstance(d["candidates"],dict) or not 2<=len(d["candidates"])<=16
            or d["baseline"] not in d["candidates"]
            or any(not isinstance(k,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}",k) for k in d["candidates"])):
        raise ValueError("explicit bounded development-only mesh screening required")
    _pin(d["development_manifest"],d["manifest_sha256"])
    cases=load_manifest(d["development_manifest"],verify=False)
    if any(c.split=="test" for c in cases): raise ValueError("test cases prohibited in geometry selection manifest")
    case=next((c for c in cases if c.id==d["case_id"]),None)
    if case is None or case.split!="validation": raise ValueError("explicit validation case required")
    g=d["gates"]
    if (not isinstance(g,dict) or set(g)!={"labels","min_dice","min_mesh_ratio","max_tetrahedra",
                  "max_edit_voxels","max_anatomy_volume_relative_change","max_mesh_volume_relative_change"}
            or not isinstance(g["labels"],list) or not g["labels"]
            or any(type(k) is not int or k<1 for k in g["labels"])
            or len(set(g["labels"]))!=len(g["labels"])
            or any(type(g[k]) not in (int,float) or not math.isfinite(g[k]) or not 0<=g[k]<=1
                   for k in ("min_dice","min_mesh_ratio","max_anatomy_volume_relative_change","max_mesh_volume_relative_change"))
            or g["min_mesh_ratio"]<=0
            or type(g["max_tetrahedra"]) is not int or g["max_tetrahedra"]<1
            or type(g["max_edit_voxels"]) is not int or g["max_edit_voxels"]<0):
        raise ValueError("explicit fidelity/quality/budget gates required")
    seen=set()
    for name,e in d["candidates"].items():
        if (not isinstance(e,dict) or set(e)!={"original","reviewed","handoff","original_sha256",
                                                "reviewed_sha256","handoff_sha256"}
                or any(not Path(e[k]).is_absolute() or Path(e[k]).is_symlink()
                       for k in ("original","reviewed","handoff"))):
            raise ValueError("pinned reviewed prepared alternatives required")
        for k,filename in (("original","manifest.json"),("reviewed","manifest.json"),
                           ("handoff","ai_handoff.json")):
            _pin(Path(e[k])/filename,e[k+"_sha256"])
        if e["handoff_sha256"] in seen: raise ValueError("duplicate prepared alternatives")
        seen.add(e["handoff_sha256"])
    return d,case


def _arm(e,source_hash,ref_hash,labels):
    a=_read_arm({k:e[k] for k in ("original","reviewed","handoff")})
    r=check_evidence(e["reviewed"])
    original=check_evidence(e["original"])
    if (a["source_sha256"]!=source_hash or a["ground_truth_sha256"]!=ref_hash
            or r["ground_truth_sha256"]!=ref_hash or r["input_sha256"]!=source_hash):
        raise ValueError("candidate does not match development reference")
    if any(k not in a["label_semantics"]["labels"] for k in labels):
        raise ValueError("undeclared evaluation class")
    # Never count an absent class as perfect Dice. Require a positive
    # development reference for every prespecified objective class.
    from ..io.volume import read_volume
    gt=read_volume(Path(e["reviewed"])/"ground_truth.npz","label")
    if any(not np.any(gt.data==k) for k in labels): raise ValueError("positive reference class coverage required")
    dice={str(k):r["metrics"][str(k)]["dice"] for k in labels}
    if any(type(v) not in (float,int) or not math.isfinite(v) or not 0<=v<=1 for v in dice.values()):
        raise ValueError("undefined development Dice")
    # Mesh preparation may vary only at these meshing/smoothing knobs.
    # All physical settings, boundary rules and mapping remain fixed.
    prepared=a["input_spec"]
    fixed={k:v for k,v in prepared.items() if k not in ("smoothing","tetgen","mesher")}
    return {"original_evidence_sha256":a["original_evidence_sha256"],
            "reviewed_evidence_sha256":a["reviewed_evidence_sha256"],"handoff_sha256":a["handoff_sha256"],
            "mesh_manifest_sha256":a["mesh_manifest_sha256"],
            "source_sha256":source_hash,"ground_truth_sha256":ref_hash,
            "label_semantics":a["label_semantics"],"mapping":a["mapping"],
            "allow_disconnected_false_lumen":a["allow_disconnected_false_lumen"],
            "fixed_preparation":fixed,"preparation":prepared,"configuration":a["configuration"],
            "original_gate_passed":original["passed"],"reviewed_dice":dice,
            "edit_voxels":a["review_edits"]["changed_voxels"],
            "volumes_mm3":a["anatomy"]["volumes_mm3"],"tears":a["anatomy"]["tears"],
            "native_mesh":a["native_mesh"]}


def _relative(base,value):
    if type(base) not in (int,float) or type(value) not in (int,float) or not math.isfinite(base) or not math.isfinite(value) or base<0 or value<0:
        raise ValueError("finite nonnegative volumes required")
    if base==0: return 0. if value==0 else None
    return abs(value-base)/base


def _score(base,arm,g):
    for k in ("source_sha256","ground_truth_sha256","label_semantics","mapping",
              "allow_disconnected_false_lumen","fixed_preparation","configuration"):
        if base[k]!=arm[k]: raise ValueError("unmatched source/semantics/physics: "+k)
    if set(base["volumes_mm3"])!=set(arm["volumes_mm3"]):
        raise ValueError("anatomy volume labels differ")
    if {x["name"] for x in base["tears"]}!={x["name"] for x in arm["tears"]}:
        raise ValueError("tear identities differ")
    anatomy={k:_relative(v,arm["volumes_mm3"][k]) for k,v in base["volumes_mm3"].items()}
    mesh={k:_relative(base["native_mesh"][k]["absolute_volume_m3"],arm["native_mesh"][k]["absolute_volume_m3"])
          for k in ("fluid","solid")}
    native=[arm["native_mesh"][k] for k in ("fluid","solid")]
    ratio=min(v["minimum_mean_ratio"] for v in native)
    tetra=sum(v["tetrahedra"] for v in native)
    edits=arm["edit_voxels"]
    min_dice=min(arm["reviewed_dice"].values())
    if (not math.isfinite(ratio) or not 0<ratio<=1.+1e-10
            or type(tetra) is not int or tetra<=0 or type(edits) is not int or edits<0):
        raise ValueError("invalid independent mesh/edit metrics")
    failures=[]
    if not arm["original_gate_passed"]: failures.append("original_segmentation_gate")
    if min_dice<g["min_dice"]: failures.append("reviewed_dice")
    if ratio<g["min_mesh_ratio"]: failures.append("mesh_mean_ratio")
    if any(v["negative_orientation_cells"] for v in native): failures.append("negative_orientation")
    if tetra>g["max_tetrahedra"]: failures.append("tetrahedra_budget")
    if edits>g["max_edit_voxels"]: failures.append("edit_budget")
    if any(v is None or v>g["max_anatomy_volume_relative_change"] for v in anatomy.values()):
        failures.append("anatomy_volume_drift")
    if any(v is None or v>g["max_mesh_volume_relative_change"] for v in mesh.values()):
        failures.append("mesh_volume_drift")
    return {"min_dice":min_dice,"worst_mesh_ratio":ratio,"tetrahedra":tetra,"edit_voxels":edits,
            "anatomy_volume_relative_change":anatomy,"mesh_volume_relative_change":mesh,
            "failures":failures,"eligible":not failures}


def pareto(scores):
    eligible={k:v for k,v in scores.items() if v["eligible"]}
    def objective(v):
        return (-v["min_dice"],-v["worst_mesh_ratio"],v["tetrahedra"],v["edit_voxels"])
    def dominates(a,b):
        x,y=objective(a),objective(b)
        return all(i<=j for i,j in zip(x,y)) and any(i<j for i,j in zip(x,y))
    return sorted(k for k,v in eligible.items()
                  if not any(dominates(w,v) for j,w in eligible.items() if j!=k))


def audit(spec):
    sha=digest(spec); d,case=_policy(spec)
    image,ref=case.load()
    source_hash,ref_hash=fingerprint(image),fingerprint(ref)
    del image,ref
    # Baseline is a reviewed reference configuration, not necessarily
    # itself eligible for selection under tighter new gates.
    arms={k:_arm(e,source_hash,ref_hash,d["gates"]["labels"]) for k,e in d["candidates"].items()}
    base=arms[d["baseline"]]
    scores={k:_score(base,a,d["gates"]) for k,a in arms.items()}
    if digest(spec)!=sha or _policy(spec)[0]!=d: raise ValueError("screening policy/assets changed")
    return {"schema":SCHEMA+".result","spec_sha256":sha,
            "manifest_sha256":d["manifest_sha256"],"case_id":case.id,
            "baseline":d["baseline"],"candidates":arms,"scores":scores,"pareto_candidates":pareto(scores),
            "state":"DEVELOPMENT_PARETO_ONLY" if any(v["eligible"] for v in scores.values()) else "NO_ELIGIBLE_CANDIDATE",
            "implementation_sha256":digest(Path(__file__)),
            "scope":"development reference-guided selection on existing reviewed geometry/native meshes; no anatomical approval, solver error, held-out accuracy or clinical optimization"}


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("spec"); q.add_argument("archive"); q.add_argument("--verify-sha256")
    a=q.parse_args(argv)
    r=audit(a.spec)
    sha=verify_archive(a.archive,a.verify_sha256,r) if a.verify_sha256 is not None else archive_pair(a.archive,r)
    print(json.dumps({"archive_sha256":sha,**r},allow_nan=False))
    return 0 if r["state"]=="DEVELOPMENT_PARETO_ONLY" else 2


if __name__=="__main__": raise SystemExit(main())
