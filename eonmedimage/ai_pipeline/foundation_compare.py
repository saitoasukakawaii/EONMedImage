"""Matched native SAM-Med3D versus VISTA3D reference comparison.

Reuses existing independent evidence, same physical prompts and ROI.
Different encoder grid/normalization remain explicit. No model rerun.
"""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from ..exchange.bundle import digest
from . import foundation_study as fs
from .native_pair import archive_pair,verify_archive

SCHEMA="eonmedimage.ai.foundation-comparison.v1"
METRICS=("dice","hd95_mm","assd_mm")


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _entry(entry,backend):
    if (not isinstance(entry,dict) or set(entry)!={"spec","run","result_sha256"}
            or not isinstance(entry["result_sha256"],str)
            or not re.fullmatch(r"[0-9a-f]{64}",entry["result_sha256"])):
        raise ValueError("explicit pinned native study required")
    d,cases,plans,contract=fs._prepare(entry["spec"])
    if {p["model"]["backend"] for p in plans.values()}!={backend}:
        raise ValueError("wrong native foundation backend")
    return d,cases,plans,contract


def _match(a,b):
    da,ca,pa,aa=a; db,cb,pb,bb=b
    if (aa["dataset_sha256"]!=bb["dataset_sha256"]
            or [(c.id,c.group) for c in ca]!=[(c.id,c.group) for c in cb]
            or any(da[k]!=db[k] for k in ("target_reference_id","min_dice","min_positive_groups"))):
        raise ValueError("unmatched reference cohort or accuracy gates")
    fields=("roi_start_xyz","roi_stop_xyz","positive_lps_mm","negative_lps_mm")
    for case in ca:
        if any(pa[case.id][k]!=pb[case.id][k] for k in fields):
            raise ValueError("matched native physical ROI and identical ordered LPS clicks required")
    return ca


def summarize(rows,*,min_groups,bootstrap_samples,seed):
    if (not rows or type(min_groups) is not int or min_groups<2
            or type(bootstrap_samples) is not int or not 100<=bootstrap_samples<=20000
            or type(seed) is not int or not 0<=seed<2**32
            or len({r["case"] for r in rows})!=len(rows)):
        raise ValueError("explicit paired group-bootstrap policy required")
    rng=np.random.default_rng(seed)
    groups={r["group"] for r in rows}
    result={}
    for metric in METRICS:
        paired={}; missing=[]
        for r in rows:
            a=r.get("sam",{}).get(metric); b=r.get("vista",{}).get(metric)
            if a is None or b is None:
                missing.append(r["case"]); continue
            if any(type(v) not in (int,float) or not math.isfinite(v) for v in (a,b)):
                raise ValueError("nonfinite paired metric")
            paired.setdefault(r["group"],[]).append((a,b))
        out={"expected_cases":len(rows),"defined_cases":len(rows)-len(missing),
             "expected_groups":len(groups),"defined_groups":len(paired),"missing_or_undefined_cases":missing,
             "sam_mean":None,"vista_mean":None,"vista_minus_sam":None,"ci95":None}
        if not missing and len(groups)>=min_groups:
            values=np.asarray([np.mean(paired[g],axis=0) for g in sorted(groups)],float)
            delta=values[:,1]-values[:,0]
            draw=np.empty(bootstrap_samples,float)
            for i in range(0,bootstrap_samples,128):
                n=min(128,bootstrap_samples-i)
                draw[i:i+n]=delta[rng.integers(0,len(delta),size=(n,len(delta)))].mean(1)
            out.update(sam_mean=float(values[:,0].mean()),vista_mean=float(values[:,1].mean()),
                       vista_minus_sam=float(delta.mean()),ci95=np.quantile(draw,[.025,.975]).tolist())
        result[metric]=out
    return result


def audit(spec_path):
    sha=digest(spec_path); d=_read(spec_path)
    if set(d)!={"schema","sam","vista","min_groups","bootstrap_samples","seed"} or d["schema"]!=SCHEMA:
        raise ValueError("explicit matched foundation comparison spec required")
    a=_entry(d["sam"],"sam-med3d-native")
    b=_entry(d["vista"],"vista3d-native")
    cases=_match(a,b)
    reports={}
    for name,arm in (("sam",a),("vista",b)):
        e=d[name]
        r=fs.study(e["spec"],e["run"],verify_sha256=e["result_sha256"])
        if set(q["case"] for q in r["cases"])!={c.id for c in cases} or len(r["cases"])!=len(cases):
            raise ValueError("native result case coverage differs")
        reports[name]=(r,{q["case"]:q for q in r["cases"]})
    rows=[]
    for case in cases:
        row={"case":case.id,"group":case.group}
        for name,arm in (("sam",a),("vista",b)):
            item=reports[name][1][case.id]
            label=str(arm[2][case.id]["model"]["labels"][0])
            if "metrics" in item:
                if item["group"]!=case.group:
                    raise ValueError("native result patient group differs")
                row[name]={k:item["metrics"][label].get(k) for k in METRICS}
                row[name+"_evidence_sha256"]=item["evidence_sha256"]
                row[name+"_reference_positive"]=item["reference_positive"]
            else:
                row[name]={k:None for k in METRICS}
                row[name+"_failure_sha256"]=item["failure_sha256"]
            row[name+"_passed"]=bool(item["passed"])
        if ("sam_reference_positive" in row and "vista_reference_positive" in row
                and row["sam_reference_positive"]!=row["vista_reference_positive"]):
            raise ValueError("reference positivity differs")
        rows.append(row)
    stats=summarize(rows,min_groups=d["min_groups"],bootstrap_samples=d["bootstrap_samples"],seed=d["seed"])
    if digest(spec_path)!=sha:
        raise ValueError("comparison spec changed")
    return {"schema":SCHEMA+".result","spec_sha256":sha,"dataset_sha256":a[3]["dataset_sha256"],
            "target_reference_id":a[0]["target_reference_id"],
            "native_result_sha256":{name:d[name]["result_sha256"] for name in reports},
            "model_runtime_policies":{name:{"device":arm[0]["device"],
                "model":next(iter(arm[2].values()))["model"],
                "inference_spacing_mm":next(iter(arm[2].values()))["inference_spacing_mm"]}
                for name,arm in (("sam",a),("vista",b))},
            "cases":rows,"statistics":stats,
            "both_study_gates_met":all(reports[k][0]["passed"] for k in reports)
                 and stats["dice"]["vista_minus_sam"] is not None,
            "scope":"same original physical prompts, target and ROI; backend-specific grids/weights may differ; descriptive comparison, not clinical superiority"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("archive"); p.add_argument("--verify-sha256")
    a=p.parse_args(argv)
    r=audit(a.spec)
    sha=verify_archive(a.archive,a.verify_sha256,r) if a.verify_sha256 is not None else archive_pair(a.archive,r)
    print(json.dumps({"archive_sha256":sha,**r},allow_nan=False))
    return 0 if r["both_study_gates_met"] else 2


if __name__=="__main__":
    raise SystemExit(main())
