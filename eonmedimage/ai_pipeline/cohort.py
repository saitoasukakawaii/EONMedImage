"""Resumable local held-out qualification using real backends when provisioned.

Every case has an independently recomputable evidence pack. No reference
mask is given to the inference backend. Failed cases remain visible; never
substitute a dummy prediction for a failed runtime.
"""
import json
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from .adapters import default_registry
from .contracts import ModelSpec,fingerprint
from .dataset import load_manifest
from .evidence import write_evidence,check_evidence

def run_cohort(manifest,model_config,destination,*,device="cpu",min_dice,min_cases=1,
               min_reference_cases=1,reuse=False,registry=None,verify_only=False):
    if type(verify_only)is not bool: raise ValueError("explicit verification mode required")
    if not np.isfinite(min_dice) or not 0<=min_dice<=1 or type(min_cases)is not int or min_cases<1 or type(min_reference_cases)is not int or min_reference_cases<1:
        raise ValueError("explicit valid Dice/coverage qualification gates required")
    cases=[c for c in load_manifest(manifest) if c.split=="test"]
    if len(cases)<min_cases: raise ValueError("insufficient held-out cases")
    doc=json.loads(Path(model_config).read_text(encoding="utf-8"))
    if set(doc)-{"model","config"}: raise ValueError("invalid model config")
    spec=ModelSpec(**doc["model"]); cfg=doc.get("config",{})
    if not isinstance(cfg,dict): raise ValueError("backend config must be an object")
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.cohort.v1","dataset_sha256":digest(manifest),"model_config_sha256":digest(model_config),
        "device_requested":device,"min_dice":min_dice,"min_cases":min_cases,"min_reference_cases":min_reference_cases}
    if root.is_symlink(): raise ValueError("symlink cohort directory")
    if root.exists():
        if not (reuse or verify_only): raise FileExistsError(root)
        if any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("cohort contract changed; use a new destination")
    elif verify_only: raise ValueError("missing frozen cohort directory")
    else:
        root.mkdir(parents=True,exist_ok=False)
        dump_json(root/"contract.json",contract)
    reg=None if verify_only else (registry if registry is not None else default_registry())
    rows=[]; metrics={str(k):[] for k in spec.labels}; coverage={str(k):0 for k in spec.labels}
    for c in cases:
        pack=root/c.id
        try:
            src,ref=c.load()
            if not set(map(int,np.unique(ref.data)))<={0,*spec.labels}: raise ValueError("reference vocabulary mismatch")
            reused=pack.exists()
            if reused:
                if not (reuse or verify_only): raise FileExistsError(pack)
                report=check_evidence(pack)
                run=json.loads((pack/"run.json").read_text())
                saved=json.loads((pack/"configuration.json").read_text())
                if run["model"]!=spec.to_dict() or saved!=cfg or run["device_requested"]!=device or report["input_sha256"]!=fingerprint(src) or report["ground_truth_sha256"]!=fingerprint(ref) or report["policy"]!={"min_dice":min_dice,"max_components":{}}:
                    raise ValueError("case evidence does not match cohort contract")
                if run.get("parent_evidence_sha256") is not None or (pack/"review.json").exists():
                    raise ValueError("reviewed corrections cannot qualify predictive accuracy")
            else:
                if verify_only: raise ValueError("missing frozen prediction evidence")
                prediction=reg.run(src,spec,device=device,**cfg)
                write_evidence(pack,src,prediction,spec,ground_truth=ref,min_dice=min_dice,device=device,configuration=cfg)
                report=check_evidence(pack)
            for k in spec.labels:
                key=str(k); m=report["metrics"][key]
                if np.any(ref.data==k): coverage[key]+=1
                if m["dice"] is not None: metrics[key].append(m["dice"])
            rows.append({"case":c.id,"passed":report["passed"],"reused":reused,"evidence_sha256":digest(pack/"manifest.json")})
        except Exception as exc:
            rows.append({"case":c.id,"passed":False,"error_type":type(exc).__name__})
    aggregate={k:{"reference_cases":coverage[k],"mean_dice":float(np.mean(v)) if v else None,"scored_cases":len(v)} for k,v in metrics.items()}
    gaps=[str(k) for k in spec.labels if coverage[str(k)]<min_reference_cases]
    result={"schema":"eonmedimage.ai.cohort.result.v1","contract":contract,"model":spec.to_dict(),
            "cases":rows,"coverage_gaps":gaps,"per_class":aggregate,"passed":all(r["passed"] for r in rows) and not gaps,
            "scope":"held-out reference comparison; group assignment and clinical generalizability are not independently established"}
    if not verify_only:
        temp=root/".summary.tmp"
        if temp.is_symlink(): raise ValueError("unsafe summary path")
        dump_json(temp,result); temp.replace(root/"summary.json")
    return result
