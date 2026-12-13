"""Durable local research DAG with independent checks and manual approval gates."""
import json,os,re
from pathlib import Path
from ..exchange.bundle import digest,dump_json
from .release import audit_release
from .scheduler import _atomic

def _order(stages):
    if not isinstance(stages,dict) or not stages: raise ValueError("nonempty stage map required")
    pending=set(stages); done=[]
    for name,s in stages.items():
        if not isinstance(name,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,48}",name) or not isinstance(s,dict) or set(s)!={"depends_on","check"}:
            raise ValueError("invalid stage")
        d=s["depends_on"]
        if not isinstance(d,list) or len(set(d))!=len(d) or not set(d)<=set(stages) or name in d:
            raise ValueError("invalid stage dependencies")
    while pending:
        ready=sorted(k for k in pending if set(stages[k]["depends_on"])<=set(done))
        if not ready: raise ValueError("cyclic stage dependencies")
        done.extend(ready); pending.difference_update(ready)
    return done

def audit_workflow(spec,destination,*,reuse=False):
    """Independent check-only orchestration; no autonomous patient approval.

    Each stage refers to an existing artifact via a supported release
    checker. Missing artifacts block downstream stages. Never execute
    arbitrary commands from a workflow JSON.
    """
    path=Path(spec); doc=json.loads(path.read_text())
    if set(doc)!={"schema","stages"} or doc["schema"]!="eonmedimage.ai.research-workflow.v1":
        raise ValueError("unsupported research workflow")
    order=_order(doc["stages"])
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.research-workflow.run.v1","spec_sha256":digest(path),"order":order}
    if root.is_symlink(): raise ValueError("unsafe workflow directory")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("changed workflow contract")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    lock=root/"RUNNING.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    results={}
    try:
        for name in order:
            stage=doc["stages"][name]; blocked=[k for k in stage["depends_on"] if not results[k]["passed"]]
            if blocked: results[name]={"passed":False,"state":"BLOCKED","dependencies":blocked}
            else:
                r=audit_release({"schema":"eonmedimage.ai.release.v1","required":[name],"stages":{name:stage["check"]}})
                results[name]=r["stages"][name]
            _atomic(root/"status.json",{"passed":False,"state":"AUDITING","stages":results})
        out={"passed":all(v["passed"] for v in results.values()),"stages":results,
             "state":"AUDITED","contract_sha256":digest(root/"contract.json"),
             "scope":"local evidence dependency audit; no medical deployment approval"}
        _atomic(root/"status.json",out); return out
    finally: lock.unlink(missing_ok=True)
