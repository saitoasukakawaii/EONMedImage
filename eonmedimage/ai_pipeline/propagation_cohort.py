"""Read-only paired segmentation-to-FSI cohort sensitivity, without censoring.

All frozen test cases are enumerated, including missing or failed pairs.
Statistics are descriptive; manual edits, geometry and discretization
effects are confounded and cannot establish causal error propagation.
"""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.stats import spearmanr

from ..exchange.bundle import digest
from .dataset import load_manifest
from .native_pair import archive_pair,verify_archive

SCHEMA="eonmedimage.ai.propagation-cohort.v1"


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _sha(value):
    if not isinstance(value,str) or not re.fullmatch(r"[0-9a-f]{64}",value):
        raise ValueError("externally pinned SHA256 required")
    return value


def _delta(a,b):
    if a is None or b is None:
        return None
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in (a,b)):
        raise ValueError("finite paired metric required")
    return float(b-a)


def _flatten(prefix,obj):
    rows={}
    for k,v in obj.items():
        name=prefix+"."+str(k)
        if isinstance(v,dict):
            rows.update(_flatten(name,v))
        elif type(v) in (int,float) and math.isfinite(v):
            rows[name]=float(v)
        elif v is None:
            rows[name]=None
        else:
            raise ValueError("non-numeric propagation metric")
    return rows


def _pair(entry,model_a,model_b):
    """Bind ordered original prediction identities before native checks."""
    from .downstream_audit import audit_downstream
    if not isinstance(entry,dict) or set(entry)!={"spec","archive","archive_sha256"}:
        raise ValueError("explicit existing downstream pair required")
    sha=_sha(entry["archive_sha256"])
    if digest(entry["archive"])!=sha:
        raise ValueError("downstream archive identity differs")
    spec_sha=digest(entry["spec"])
    spec=_read(entry["spec"])
    if set(spec)!={"baseline","variant","gates"}:
        raise ValueError("invalid downstream spec")
    for arm,model in (("baseline",model_a),("variant",model_b)):
        if digest(Path(spec[arm]["original"])/"manifest.json")!=model["evidence_sha256"]:
            raise ValueError("downstream prediction identity or arm order differs")
    if model_a["evidence_sha256"]==model_b["evidence_sha256"]:
        raise ValueError("distinct prediction evidence required")
    result=audit_downstream(**spec)
    verify_archive(entry["archive"],sha,result)
    if digest(entry["spec"])!=spec_sha:
        raise ValueError("downstream spec changed during audit")
    metrics={}
    for label in sorted(set(model_a["metrics"])|set(model_b["metrics"])):
        for key in ("dice","hd95_mm","assd_mm","volume_relative_error"):
            a=model_a["metrics"].get(label,{}).get(key)
            b=model_b["metrics"].get(label,{}).get(key)
            metrics[f"segmentation.{label}.{key}_delta"]=_delta(a,b)
    metrics.update(_flatten("downstream",result["changes"]))
    for arm in ("baseline","variant"):
        if result[arm]["original_gate_passed"]!= (model_a if arm=="baseline" else model_b)["passed"]:
            raise ValueError("original segmentation gate differs")
        edits=result[arm]["review_edits"]
        count=edits.get("changed_voxels")
        if type(count) is not int or count<0:
            raise ValueError("invalid review edit count")
        metrics[f"review.{arm}.changed_voxels"]=float(count)
    metrics["review.changed_voxels_delta"]=metrics["review.variant.changed_voxels"]-metrics["review.baseline.changed_voxels"]
    solved=result["state"]=="PAIRED_NUMERICAL_HISTORY_CHECKED"
    if solved:
        fsi=result["numerical_sensitivity"]["variants"]["variant"]
        metrics.update(_flatten("fsi.delta",fsi["delta"]))
        rmse=fsi["outlet_waveform_rmse_m3_s"]
        if type(rmse) not in (int,float) or not math.isfinite(rmse) or rmse<0:
            raise ValueError("invalid waveform RMSE")
        metrics["fsi.outlet_waveform_rmse_m3_s"]=float(rmse)
    passed=(solved and model_a["passed"] is True and model_b["passed"] is True
            and all(result[k]["ground_truth_sha256"] is not None for k in ("baseline","variant")))
    return {"state":result["state"],"gates_met":passed,"archive_sha256":sha,"metrics":metrics}


def _group_values(rows,key,*,absolute=False):
    values={}
    for r in rows:
        v=r.get("metrics",{}).get(key)
        if v is None:
            continue
        if type(v) not in (int,float) or not math.isfinite(v):
            raise ValueError("nonfinite cohort metric")
        values.setdefault(r["group"],[]).append(abs(v) if absolute else v)
    return {k:float(np.mean(v)) for k,v in values.items()}


def summarize(rows,*,min_groups,bootstrap_samples,seed,association_label):
    """Equal group weights, complete-case gate per metric, group bootstrap."""
    if (not rows or type(min_groups) is not int or min_groups<2
            or type(bootstrap_samples) is not int or not 100<=bootstrap_samples<=20000
            or type(seed) is not int or not 0<=seed<2**32
            or type(association_label) is not int or not 1<=association_label<=6
            or len({r["case"] for r in rows})!=len(rows)):
        raise ValueError("explicit valid grouped summary policy required")
    keys=set(k for r in rows for k in r.get("metrics",{}))
    # Always expose the chosen segmentation/FSI association endpoints,
    # even when all downstream pairs are missing.
    x=f"segmentation.{association_label}.dice_delta"
    y="fsi.outlet_waveform_rmse_m3_s"
    keys|={x,y}
    groups={r["group"] for r in rows}
    rng=np.random.default_rng(seed)
    report={}
    for k in sorted(keys):
        v=_group_values(rows,k)
        missing=[r["case"] for r in rows if r.get("metrics",{}).get(k) is None]
        summary={"expected_cases":len(rows),"defined_cases":len(rows)-len(missing),
                 "expected_groups":len(groups),"defined_groups":len(v),
                 "missing_or_undefined_cases":missing,"mean":None,"ci95":None}
        if not missing and len(groups)>=min_groups:
            values=np.asarray([v[g] for g in sorted(groups)],float)
            summary["mean"]=float(values.mean())
            draws=np.empty(bootstrap_samples,float)
            for start in range(0,bootstrap_samples,128):
                count=min(128,bootstrap_samples-start)
                idx=rng.integers(0,len(values),size=(count,len(values)))
                draws[start:start+count]=values[idx].mean(axis=1)
            summary["ci95"]=np.quantile(draws,[.025,.975]).tolist()
        report[k]=summary
    assoc={"x":x+" (absolute case delta)","y":y,"spearman_rho":None,"groups":len(groups)}
    if (not report[x]["missing_or_undefined_cases"] and not report[y]["missing_or_undefined_cases"]
            and len(groups)>=max(3,min_groups)):
        a,b=_group_values(rows,x,absolute=True),_group_values(rows,y)
        av=np.asarray([a[g] for g in sorted(groups)]); bv=np.asarray([b[g] for g in sorted(groups)])
        if np.ptp(av)>0 and np.ptp(bv)>0:
            rho=float(spearmanr(av,bv).statistic)
            if math.isfinite(rho):
                assoc["spearman_rho"]=rho
    return {"metrics":report,"association":assoc,"groups":len(groups),
            "scope":"descriptive patient-group means and percentile bootstrap; no causal or clinical inference"}


def audit(spec_path):
    from .dissection_ensemble import study
    sha=digest(spec_path); doc=_read(spec_path)
    fields={"schema","ensemble_spec","ensemble_run","ensemble_result_sha256","baseline_model",
            "variant_model","pairs","min_groups","bootstrap_samples","seed","association_label"}
    if (set(doc)!=fields or doc["schema"]!=SCHEMA
            or any(not isinstance(doc[k],str) or not doc[k] for k in ("baseline_model","variant_model"))
            or doc["baseline_model"]==doc["variant_model"] or not isinstance(doc["pairs"],dict)):
        raise ValueError("exact frozen propagation cohort specification required")
    policy=_read(doc["ensemble_spec"])
    model_names={r["name"] for r in policy["models"]}
    if not {doc["baseline_model"],doc["variant_model"]}<=model_names:
        raise ValueError("ordered pair must belong to the frozen ensemble")
    result=study(doc["ensemble_spec"],doc["ensemble_run"],verify_only=True,
                 expected_sha256=_sha(doc["ensemble_result_sha256"]))
    cases={c.id:c.group for c in load_manifest(policy["evaluation_manifest"],verify=False) if c.split=="test"}
    evidence={r["case"]:r["models"] for r in result["cases"] if r["split"]=="test"}
    if not cases or set(cases)!=set(evidence) or set(doc["pairs"])!=set(cases):
        raise ValueError("all frozen test cases must be listed; use null for missing pairs")
    rows=[]
    for case,group in sorted(cases.items()):
        entry=doc["pairs"][case]
        row={"case":case,"group":group,"state":"MISSING","gates_met":False}
        if entry is not None:
            try:
                row.update(_pair(entry,evidence[case][doc["baseline_model"]],
                                 evidence[case][doc["variant_model"]]))
            except Exception as exc:
                row.update(state="AUDIT_FAILED",error_type=type(exc).__name__)
        rows.append(row)
    stats=summarize(rows,min_groups=doc["min_groups"],bootstrap_samples=doc["bootstrap_samples"],
                    seed=doc["seed"],association_label=doc["association_label"])
    if digest(spec_path)!=sha:
        raise ValueError("propagation specification changed")
    return {"schema":SCHEMA+".result","spec_sha256":sha,
            "ensemble_result_sha256":doc["ensemble_result_sha256"],"baseline_model":doc["baseline_model"],
            "variant_model":doc["variant_model"],"cases":rows,"statistics":stats,
            "all_declared_pair_gates_met":all(r["gates_met"] for r in rows) and stats["groups"]>=doc["min_groups"],
            "scope":"existing reviewed sensitivity cases only; segmentation, manual edits and discretization confounded"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("archive"); p.add_argument("--verify-sha256")
    a=p.parse_args(argv)
    r=audit(a.spec)
    sha=verify_archive(a.archive,a.verify_sha256,r) if a.verify_sha256 is not None else archive_pair(a.archive,r)
    print(json.dumps({"archive_sha256":sha,**r},allow_nan=False))
    return 0 if r["all_declared_pair_gates_met"] else 2


if __name__=="__main__":
    raise SystemExit(main())
