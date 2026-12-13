"""Compare numerically accepted reviewed FSI variants without rerunning them."""
import csv
import json
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest
from .evidence import check_evidence
from .solver_qualification import check_handoff,audit_history

def _read_case(entry,gates):
    if set(entry)!={"evidence","handoff","execution"}: raise ValueError("explicit case evidence/handoff/execution required")
    evidence=Path(entry["evidence"]); handoff=Path(entry["handoff"]); execution=Path(entry["execution"])
    if execution.is_symlink() or any(p.is_symlink() for p in execution.rglob("*")): raise ValueError("unsafe execution directory")
    h=check_handoff(evidence,handoff)
    r=json.loads((execution/"qualification.json").read_text())
    if h["scope"]!="PREPARED_NOT_SOLVED" or r.get("state")!="NUMERICAL_GATES_PASSED" or r.get("handoff_sha256")!=digest(handoff/"ai_handoff.json") or r.get("source_manifest_sha256")!=h["source_manifest_sha256"]:
        raise ValueError("missing matching numerical receipt")
    case=execution/"case"
    if any(digest(case/p)!=sha for p,sha in h["downstream_files"].items()): raise ValueError("executed inputs differ")
    cfg=json.loads((case/"case.yaml").read_text()); physics=cfg["fsi"]
    hist=case/"results/fsi.csv"
    if r["run"]["history_sha256"]!=digest(hist) or r["run"]["case_sha256"]!=digest(case/"case.yaml"):
        raise ValueError("solver history or configuration changed")
    audit=audit_history(hist,steps=physics["steps"],dt=physics["dt"],flow_rate=physics["inlet"]["flow_rate"],**gates)
    if not audit["passed"]: raise ValueError("independent numerical gate failed")
    with hist.open(newline="") as f: rows=list(csv.DictReader(f))
    def arr(k): return np.array([float(x[k]) for x in rows])
    t=arr("time"); q=arr("endpoint_outlet_flow"); w=arr("stage_wall_flux")
    if not np.isfinite(q).all() or not np.isfinite(w).all(): raise ValueError("nonfinite flow history")
    integral=float(np.sum(np.diff(t)*(q[:-1]+q[1:])/2))
    return {"source":check_evidence(evidence)["input_sha256"],"prediction":h["prediction_sha256"],
            "configuration":cfg,"solver":r["run"]["solver_sha256"],"time":t,"outlet":q,
            "metrics":{"outlet_integral_over_recorded_interval_m3":integral,
                       "max_abs_endpoint_outlet_flow_m3_s":float(max(abs(q))),
                       "max_abs_stage_wall_flux_m3_s":float(max(abs(w))),"min_endpoint_j":audit["min_endpoint_j"]},
            "history_sha256":digest(hist)}

def compare_fsi_variants(baseline,variants,*,max_mass_m3_s,max_inlet_error_m3_s,max_residual):
    if not isinstance(variants,dict) or not variants or "baseline" in variants:
        raise ValueError("named segmentation variants required")
    gates={"max_mass_m3_s":max_mass_m3_s,"max_inlet_error_m3_s":max_inlet_error_m3_s,"max_residual":max_residual}
    base=_read_case(baseline,gates); result={}
    for name,entry in variants.items():
        v=_read_case(entry,gates)
        if v["source"]!=base["source"] or v["solver"]!=base["solver"] or v["configuration"]!=base["configuration"] or not np.array_equal(v["time"],base["time"]):
            raise ValueError("comparison requires same source, solver, complete configuration and time grid")
        if v["prediction"]==base["prediction"]: raise ValueError("variant segmentation must differ")
        d=v["outlet"]-base["outlet"]
        result[name]={"prediction_sha256":v["prediction"],"history_sha256":v["history_sha256"],
                      "metrics":v["metrics"],"delta":{k:v["metrics"][k]-x for k,x in base["metrics"].items()},
                      "outlet_waveform_rmse_m3_s":float(np.sqrt(np.mean(d*d)))}
    return {"baseline":base["metrics"],"baseline_history_sha256":base["history_sha256"],"variants":result,
            "scope":"paired numerically qualified FSI sensitivity; not uncertainty calibration or clinical validation"}
