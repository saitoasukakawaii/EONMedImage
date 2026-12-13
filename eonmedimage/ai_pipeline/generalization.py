"""Independent site/scanner-stratified metrics with group and coverage gates."""
import json
from pathlib import Path
import numpy as np
from .dataset import load_manifest
from .evidence import check_evidence
from .contracts import fingerprint

def evaluate_sites(manifest,site_spec,cohort_dir,*,min_groups_per_stratum,min_mean_dice):
    if type(min_groups_per_stratum)is not int or min_groups_per_stratum<1 or not np.isfinite(min_mean_dice) or not 0<=min_mean_dice<=1:
        raise ValueError("explicit stratum gates required")
    cases=load_manifest(manifest)
    rows=json.loads(Path(site_spec).read_text())
    if set(rows)!={c.id for c in cases}: raise ValueError("metadata must cover exactly the declared dataset")
    train_sites=set(); train_scanners=set()
    for c in cases:
        r=rows[c.id]
        if set(r)!={"site","scanner"} or any(not isinstance(r[k],str) or not r[k] for k in r):
            raise ValueError("explicit nonidentifying site/scanner categories required")
        if c.split!="test": train_sites.add(r["site"]); train_scanners.add(r["scanner"])
    result={}; failures=[]; expected_model=None; expected_config=None
    for c in cases:
        if c.split!="test": continue
        r=rows[c.id]
        try:
            image,ref=c.load()
            pack=Path(cohort_dir)/c.id
            if (pack/"review.json").exists(): raise ValueError("reviewed labels cannot qualify prediction")
            report=check_evidence(pack)
            run=json.loads((pack/"run.json").read_text())
            cfg=json.loads((pack/"configuration.json").read_text())
            identity=(cfg,run["device_requested"])
            if expected_model is None: expected_model=run["model"]; expected_config=identity
            if run["model"]!=expected_model or identity!=expected_config or run.get("parent_evidence_sha256") is not None or report["input_sha256"]!=fingerprint(image) or report["ground_truth_sha256"]!=fingerprint(ref):
                raise ValueError("cohort identity mismatch")
            scores={k:m["dice"] for k,m in report["metrics"].items() if m.get("dice") is not None}
            if not scores or not report["passed"]: raise ValueError("failed case")
            for field in ("site","scanner"):
                key=(field,r[field])
                v=result.setdefault(key,{"groups":set(),"classes":{},"cases":0})
                v["groups"].add(c.group); v["cases"]+=1
                for k,d in scores.items(): v["classes"].setdefault(k,[]).append(d)
        except Exception as exc:
            failures.append({"case":c.id,"error_type":type(exc).__name__})
    summary=[]
    for (field,name),v in sorted(result.items()):
        scores={k:float(np.mean(x)) for k,x in v["classes"].items()}
        required={str(k) for k in expected_model["labels"]}
        mean=min(scores.values())
        summary.append({"stratum":field,"category":name,"groups":len(v["groups"]),"cases":v["cases"],
                        "class_mean_dice":scores,"unseen_in_development":name not in (train_sites if field=="site" else train_scanners),
                        "passed":len(v["groups"])>=min_groups_per_stratum and required<=set(scores) and mean>=min_mean_dice})
    return {"strata":summary,"failures":failures,"passed":bool(summary) and not failures and all(x["passed"] for x in summary),
            "scope":"stratified held-out agreement; supplied site metadata is not independently authenticated"}
