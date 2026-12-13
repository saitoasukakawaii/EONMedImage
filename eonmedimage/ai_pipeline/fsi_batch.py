"""Resumable reviewed FSI ensemble runner with no implicit retries."""
import json,os,re
from pathlib import Path
from ..exchange.bundle import digest,dump_json
from .solver_qualification import check_handoff,qualify_fsi
from .fsi_sensitivity import _read_case,compare_fsi_variants

def run_fsi_batch(cases,destination,*,executable,solver_sha256,gates,timeout_s=1800,reuse=False):
    if not isinstance(cases,dict) or not cases or any(not isinstance(k,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,48}",k) for k in cases):
        raise ValueError("explicit unique named cases required")
    if set(gates)!={"max_mass_m3_s","max_inlet_error_m3_s","max_residual"}:
        raise ValueError("explicit numerical gates required")
    exe=Path(executable).resolve(strict=True)
    if not exe.is_file() or digest(exe)!=solver_sha256: raise ValueError("solver identity mismatch")
    identities={}
    for name,c in cases.items():
        if set(c)!={"evidence","handoff"}: raise ValueError("explicit reviewed evidence and prepared handoff required")
        r=check_handoff(c["evidence"],c["handoff"])
        if r["scope"]!="PREPARED_NOT_SOLVED": raise ValueError("FSI handoff required")
        identities[name]={"source_manifest_sha256":r["source_manifest_sha256"],
                          "handoff_sha256":digest(Path(c["handoff"])/"ai_handoff.json")}
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.fsi-batch.v1","solver_sha256":solver_sha256,"cases":identities,
              "gates":gates,"timeout_s":timeout_s}
    if root.is_symlink(): raise ValueError("unsafe batch directory")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("changed batch contract or missing reuse approval")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    lock=root/"RUNNING.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    rows={}; accepted={}
    try:
        for name,c in cases.items():
            execution=root/name; existed=execution.exists()
            entry={**c,"execution":str(execution)}
            try:
                if not existed:
                    q=qualify_fsi(c["evidence"],c["handoff"],exe,execution,solver_sha256=solver_sha256,timeout_s=timeout_s,**gates)
                    if not q["audit"]["passed"]: raise ValueError("numerical gate failed")
                # Independently recheck the actual history, not merely success status.
                r=_read_case(entry,gates)
                if r["solver"]!=solver_sha256: raise ValueError("execution solver mismatch")
                rows[name]={"passed":True,"reused":existed,"history_sha256":r["history_sha256"],"metrics":r["metrics"]}
                accepted[name]=entry
            except Exception as exc:
                rows[name]={"passed":False,"reused":existed,"error_type":type(exc).__name__}
        result={"passed":len(accepted)==len(cases),"cases":rows,"contract_sha256":digest(root/"contract.json"),
                "scope":"reviewed native FSI batch; failed existing runs require operator investigation"}
        # Sensitivity comparison is separate from numerical success; different
        # boundary conditions may be acceptable batch cases but not paired variants.
        tmp=root/".summary.tmp"
        if tmp.is_symlink(): raise ValueError("unsafe summary")
        dump_json(tmp,result); tmp.replace(root/"summary.json"); return result
    finally: lock.unlink(missing_ok=True)
