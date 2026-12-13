"""Independent held-out physical-flow comparison for reviewed FSI cases.

The operator must establish that measurements were not used to prescribe
or tune any BC/material. Numerical qualification alone is not physiology.
"""
import csv
import json
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest
from .solver_qualification import check_handoff

def compare_outlet_waveform(history,measurement,*,reference_independent,flow_scale_m3_s,
                            max_nrmse,max_abs_error_m3_s):
    if reference_independent is not True or not np.isfinite([flow_scale_m3_s,max_nrmse,max_abs_error_m3_s]).all() or min(flow_scale_m3_s,max_nrmse,max_abs_error_m3_s)<=0:
        raise ValueError("explicit independent measured outlet reference and positive gates required")
    def read(path,time_key,value_key):
        with Path(path).open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
        t=np.array([float(r[time_key]) for r in rows]); q=np.array([float(r[value_key]) for r in rows])
        if len(t)<2 or not np.isfinite(t).all() or not np.isfinite(q).all() or np.any(np.diff(t)<=0):
            raise ValueError("finite strictly increasing waveform required")
        return t,q
    t,q=read(history,"time","endpoint_outlet_flow")
    tm,qm=read(measurement,"time_s","outlet_flow_m3_s")
    if tm[0]<t[0] or tm[-1]>t[-1]: raise ValueError("measurements outside simulated interval; no extrapolation")
    error=np.interp(tm,t,q)-qm
    rmse=float(np.sqrt(np.mean(error**2))); nrmse=rmse/flow_scale_m3_s; maxerr=float(np.max(abs(error)))
    return {"samples":len(tm),"rmse_m3_s":rmse,"nrmse":nrmse,"max_abs_error_m3_s":maxerr,
            "mean_bias_m3_s":float(np.mean(error)),"passed":nrmse<=max_nrmse and maxerr<=max_abs_error_m3_s,
            "scope":"independent total outward endpoint flow comparison; no inferred time/phase alignment"}

def qualify_patient_flow(evidence,handoff,execution,measurement,*,reference_independent,
                         flow_scale_m3_s,max_nrmse,max_abs_error_m3_s):
    """Bind independent measurements to a completed, immutable reviewed case."""
    h=check_handoff(evidence,handoff)
    root=Path(execution); q=json.loads((root/"qualification.json").read_text())
    if h.get("scope")!="PREPARED_NOT_SOLVED" or q.get("state")!="NUMERICAL_GATES_PASSED" or not q.get("audit",{}).get("passed") or q.get("handoff_sha256")!=digest(Path(handoff)/"ai_handoff.json") or q.get("source_manifest_sha256")!=h.get("source_manifest_sha256"):
        raise ValueError("passed, matching numerical qualification required")
    case=root/"case"
    if case.is_symlink() or any(p.is_symlink() for p in case.rglob("*")): raise ValueError("execution symlink")
    for path,sha in h["downstream_files"].items():
        p=case/path
        if not p.resolve().is_relative_to(case.resolve()) or digest(p)!=sha:
            raise ValueError("executed inputs changed")
    history=case/"results/fsi.csv"
    if digest(history)!=q["run"]["history_sha256"]: raise ValueError("execution history changed")
    result=compare_outlet_waveform(history,measurement,reference_independent=reference_independent,
                                  flow_scale_m3_s=flow_scale_m3_s,max_nrmse=max_nrmse,max_abs_error_m3_s=max_abs_error_m3_s)
    return {**result,"history_sha256":digest(history),"measurement_sha256":digest(measurement),
            "execution_receipt_sha256":digest(root/"qualification.json")}
