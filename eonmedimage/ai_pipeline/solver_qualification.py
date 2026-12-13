"""Local reviewed AI-to-native-FSI verification, no automatic anatomical approval."""
import csv
import json
from pathlib import Path
import shutil
import numpy as np
from ..exchange.bundle import digest,dump_json
from .evidence import check_evidence

def check_handoff(evidence,handoff):
    """Bind downstream prepared bytes to the reviewed segmentation."""
    src=Path(evidence); root=Path(handoff)
    report=check_evidence(src)
    if not report["passed"] or not (src/"review.json").is_file():
        raise ValueError("accepted review required")
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("handoff symlink forbidden")
    receipt=json.loads((root/"ai_handoff.json").read_text())
    if receipt.get("schema")!="eonmedimage.ai.handoff.v1" or receipt.get("source_manifest_sha256")!=digest(src/"manifest.json") or receipt.get("prediction_sha256")!=report["prediction_sha256"]:
        raise ValueError("handoff evidence binding mismatch")
    if receipt.get("model")!=json.loads((src/"run.json").read_text())["model"]:
        raise ValueError("handoff model identity mismatch")
    case=root/"case"
    files={p.relative_to(case).as_posix():digest(p) for p in sorted(case.rglob("*")) if p.is_file()}
    if not files or receipt.get("downstream_files")!=files:
        raise ValueError("handoff prepared bytes changed")
    return receipt

def audit_history(csv_path,*,steps,dt,max_mass_m3_s,max_inlet_error_m3_s,max_residual,flow_rate=None):
    """Independently reconstruct conservation from native history columns."""
    if type(steps)is not int or steps<1 or not np.isfinite([dt,max_mass_m3_s,max_inlet_error_m3_s,max_residual]).all() or min(dt,max_mass_m3_s,max_inlet_error_m3_s,max_residual)<=0:
        raise ValueError("explicit positive solver acceptance limits required")
    with Path(csv_path).open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    if len(rows)!=steps or [int(r["step"]) for r in rows]!=list(range(1,steps+1)):
        raise ValueError("incomplete native history")
    def a(k):
        out=np.array([float(r[k]) for r in rows])
        if not np.isfinite(out).all(): raise ValueError("nonfinite native output")
        return out
    if not np.allclose(a("time"),dt*np.arange(1,steps+1),rtol=1e-9,atol=1e-12):
        raise ValueError("native time grid mismatch")
    imbalance=a("stage_inlet_flow")-a("stage_outlet_flow")-a("stage_wall_flux")
    reported=a("stage_mass_residual")
    target=a("target_endpoint_flow")
    expected_mismatch=None
    if flow_rate is not None:
        from ..hemodynamics.flow import cycle_volume
        samples=np.asarray(flow_rate["samples"],float); period=float(flow_rate["period"])
        if samples.ndim!=2 or samples.shape[1]!=2: raise ValueError("invalid inlet waveform")
        cycle_volume(samples[:,0],samples[:,1],period)
        expected=np.interp(np.mod(a("time"),period),np.r_[samples[:,0],period],np.r_[samples[:,1],samples[0,1]])
        expected_mismatch=float(np.max(abs(target-expected)))
        target=expected
    inlet=a("endpoint_inlet_flow")-target
    residual=a("residual")
    minimum_j=float(min(a("endpoint_min_fluid_j").min(),a("endpoint_min_solid_j").min()))
    mismatch=float(np.max(abs(imbalance-reported)))
    values={"max_independent_mass_residual_m3_s":float(np.max(abs(imbalance))),
            "max_reported_mass_mismatch_m3_s":mismatch,
            "max_inlet_error_m3_s":float(np.max(abs(inlet))),
            "max_residual":float(np.max(abs(residual))),"min_endpoint_j":minimum_j,
            "max_target_waveform_mismatch_m3_s":expected_mismatch}
    return {**values,"passed":values["max_independent_mass_residual_m3_s"]<=max_mass_m3_s and
            mismatch<=max(1e-14,max_mass_m3_s*1e-3) and values["max_inlet_error_m3_s"]<=max_inlet_error_m3_s
            and values["max_residual"]<=max_residual and minimum_j>0
            and (expected_mismatch is None or expected_mismatch<=max(1e-15,max_inlet_error_m3_s*1e-3))}

def qualify_fsi(evidence,handoff,executable,destination,*,solver_sha256,
                max_mass_m3_s,max_inlet_error_m3_s,max_residual,timeout_s=1800):
    """Execute a copy; preserve the immutable AI handoff and original evidence."""
    from ..exchange.run_prepared import run_prepared,verify_prepared
    r=check_handoff(evidence,handoff)
    if r["scope"]!="PREPARED_NOT_SOLVED": raise ValueError("FSI handoff required")
    exe=Path(executable).resolve(strict=True)
    if digest(exe)!=solver_sha256: raise ValueError("solver identity mismatch")
    source=Path(handoff)/"case"; cfg=verify_prepared(source)
    flow_rate=cfg["fsi"]["inlet"].get("flow_rate")
    if not isinstance(flow_rate,dict) or not {"samples","period"}<=set(flow_rate):
        raise ValueError("explicit periodic inlet flow waveform required for independent FSI qualification")
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    try:
        case=dest/"case"; shutil.copytree(source,case)
        receipt=run_prepared(case,exe,timeout_s=timeout_s)
        if digest(exe)!=solver_sha256 or receipt["solver_sha256"]!=solver_sha256:
            raise ValueError("solver changed during execution")
        q=audit_history(case/"results/fsi.csv",steps=cfg["fsi"]["steps"],dt=cfg["fsi"]["dt"],
                        max_mass_m3_s=max_mass_m3_s,max_inlet_error_m3_s=max_inlet_error_m3_s,max_residual=max_residual,flow_rate=flow_rate)
        result={"state":"NUMERICAL_GATES_PASSED" if q["passed"] else "NUMERICAL_GATES_FAILED",
                "handoff_sha256":digest(Path(handoff)/"ai_handoff.json"),"source_manifest_sha256":r["source_manifest_sha256"],
                "run":receipt,"audit":q,"scope":"local reviewed research case; not patient physiological or clinical validation"}
        dump_json(dest/"qualification.json",result); return result
    except Exception as exc:
        dump_json(dest/"qualification.json",{"state":"FAILED","error_type":type(exc).__name__})
        raise
