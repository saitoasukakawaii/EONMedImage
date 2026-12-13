"""Paired held-out ablations on immutable, independently rechecked evidence."""
import json
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest
from .contracts import fingerprint
from .dataset import load_manifest
from .evidence import check_evidence

def compare_studies(manifest,baseline,variants,*,bootstrap_samples=2000,seed=0):
    """Use all prespecified test cases, paired by patient group.

    Dice differences are first averaged across cases in each patient group,
    then bootstrap groups, not individual voxels or slices. Failed/missing
    evidence is an explicit failure, never excluded to improve a result.
    """
    if not isinstance(variants,dict) or not variants or type(bootstrap_samples)is not int or not 100<=bootstrap_samples<=20000 or type(seed)is not int or seed<0:
        raise ValueError("explicit named variants and bootstrap policy required")
    cases=[c for c in load_manifest(manifest) if c.split=="test"]
    if not cases: raise ValueError("independent test cohort required")
    roots={"baseline":Path(baseline)}
    if "baseline" in variants: raise ValueError("reserved variant name")
    roots.update({k:Path(v) for k,v in variants.items()})
    models={}; configurations={}; policies={}; reports={}; failures=[]; gate_failures=[]
    for name,root in roots.items():
        for c in cases:
            try:
                src,ref=c.load(); pack=root/c.id
                if (pack/"review.json").exists(): raise ValueError("corrected labels cannot qualify prediction")
                report=check_evidence(pack); run=json.loads((pack/"run.json").read_text())
                cfg=json.loads((pack/"configuration.json").read_text())
                if report["input_sha256"]!=fingerprint(src) or report["ground_truth_sha256"]!=fingerprint(ref) or run.get("parent_evidence_sha256") is not None:
                    raise ValueError("evidence dataset mismatch")
                ident=(cfg,run["device_requested"])
                if name in models and (models[name]!=run["model"] or configurations[name]!=ident or policies[name]!=report["policy"]):
                    raise ValueError("mixed model/runtime/policy within variant")
                models[name]=run["model"]; configurations[name]=ident; policies[name]=report["policy"]
                reports[name,c.id]=report
                if not report["passed"]: gate_failures.append({"variant":name,"case":c.id,"issues":report["issues"]})
            except Exception as exc:
                failures.append({"variant":name,"case":c.id,"error_type":type(exc).__name__})
    if failures: return {"passed":False,"failures":failures,"comparisons":[],"scope":"incomplete paired study"}
    labels=models["baseline"]["labels"]
    if any(v["labels"]!=labels or v["required"]!=models["baseline"]["required"] or v["modality"]!=models["baseline"]["modality"] for v in models.values()) or any(p!=policies["baseline"] for p in policies.values()):
        raise ValueError("mismatched label semantics or evaluation policy")
    rng=np.random.default_rng(seed); comparisons=[]
    for name in variants:
        for k in map(str,labels):
            groups={}
            for c in cases:
                a=reports["baseline",c.id]["metrics"][k].get("dice")
                b=reports[name,c.id]["metrics"][k].get("dice")
                if a is None or b is None:
                    # Both absent is not a scored case; asymmetric absence
                    # must be scored as zero to avoid censoring mistakes.
                    if a is None and b is None: continue
                    a=0. if a is None else a; b=0. if b is None else b
                groups.setdefault(c.group,[]).append((a,b))
            if len(groups)<2:
                comparisons.append({"variant":name,"label":k,"groups":len(groups),"status":"INSUFFICIENT_COVERAGE"}); continue
            paired=np.asarray([np.mean(v,axis=0) for _,v in sorted(groups.items())])
            diff=paired[:,1]-paired[:,0]
            # Bound memory for large grouped cohorts.
            samples=np.empty(bootstrap_samples)
            for start in range(0,bootstrap_samples,256):
                end=min(start+256,bootstrap_samples)
                samples[start:end]=diff[rng.integers(0,len(diff),size=(end-start,len(diff)))].mean(axis=1)
            comparisons.append({"variant":name,"label":k,"groups":len(groups),"baseline_mean":float(paired[:,0].mean()),
                "variant_mean":float(paired[:,1].mean()),"delta_dice":float(diff.mean()),
                "bootstrap_ci95":np.percentile(samples,[2.5,97.5]).tolist(),"status":"SCORED"})
    return {"passed":not gate_failures and all(r["status"]=="SCORED" for r in comparisons),"comparisons":comparisons,
            "models":models,"dataset_sha256":digest(manifest),"failures":[],"case_gate_failures":gate_failures,
            "scope":"paired group-bootstrap descriptive ablation; not proof of clinical superiority"}
