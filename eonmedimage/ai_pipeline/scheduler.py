"""Local durable Slurm accounting ledger. No automatic submission/cancellation."""
import json, os, re, subprocess, tempfile
from pathlib import Path
from datetime import datetime,timezone
from ..exchange.bundle import digest,dump_json

_ACTIVE={"PENDING","RUNNING","CONFIGURING","COMPLETING","SUSPENDED","RESIZING","REQUEUED","REQUEUE_FED","REQUEUE_HOLD"}
_TERMINAL={"COMPLETED","FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","PREEMPTED","BOOT_FAIL","DEADLINE","REVOKED"}

def _job_id(value):
    if not isinstance(value,str) or not re.fullmatch(r"[1-9][0-9]{0,19}",value):
        raise ValueError("explicit single non-array Slurm job ID required")
    return value

def _atomic(path,obj):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(prefix=".ledger-",dir=path.parent); os.close(fd)
    try:
        dump_json(tmp,obj)
        with open(tmp,"r+b") as stream: os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)

def _contract(directory):
    root=Path(directory).absolute()
    if root.is_symlink() or any((root/n).is_symlink() for n in ("job.json","submit.sh")):
        raise ValueError("unsafe job directory")
    doc=json.loads((root/"job.json").read_text())
    if doc.get("schema")!="eonmedimage.ai.training-job.v1": raise ValueError("unknown training job")
    for k in ("python","manifest","configuration"):
        if digest(doc[k])!=doc[k+"_sha256"]: raise ValueError("job inputs changed")
    return root,{"job_sha256":digest(root/"job.json"),"script_sha256":digest(root/"submit.sh")}

def register_job(directory,job_id,*,submitted_by_operator):
    """Associate an ID returned by the operator's sbatch; this does not prove ownership."""
    if submitted_by_operator is not True: raise ValueError("explicit operator submission required")
    job_id=_job_id(job_id); root,contract=_contract(directory)
    path=root/"slurm-ledger.json"
    if path.exists() or path.is_symlink(): raise FileExistsError(path)
    doc={"schema":"eonmedimage.ai.slurm.v1","job_id":job_id,"contract":contract,
         "observations":[],"state":"REGISTERED","scope":"local accounting, not training qualification"}
    with path.open("x",encoding="utf-8") as f: json.dump(doc,f,allow_nan=False)
    return doc

def _state(raw):
    raw=raw.strip().split()[0].rstrip("+") if raw.strip() else ""
    return raw if raw in _ACTIVE|_TERMINAL else "UNKNOWN"

def parse_accounting(stdout,job_id):
    """Strict parsable2 fields JobIDRaw,State,ExitCode,ElapsedRaw; ignore steps."""
    job_id=_job_id(job_id)
    rows=[]
    for line in stdout.splitlines():
        fields=line.strip().split("|")
        if len(fields)==5 and fields[-1]=="": fields.pop()
        if not fields or fields[0]!=job_id: continue
        if len(fields)!=4 or not re.fullmatch(r"[0-9]+:[0-9]+",fields[2]) or not fields[3].isdigit():
            raise ValueError("invalid Slurm accounting row")
        state=_state(fields[1]); code,signal=map(int,fields[2].split(":"))
        if state=="COMPLETED" and (code or signal): state="FAILED"
        rows.append({"state":state,"exit_code":code,"signal":signal,"elapsed_s":int(fields[3])})
    if len(rows)>1: raise ValueError("ambiguous top-level accounting rows")
    return rows[0] if rows else None

def poll_job(directory,*,sacct="sacct",squeue="squeue",timeout_s=30,_run=subprocess.run):
    root,contract=_contract(directory); path=root/"slurm-ledger.json"
    if path.is_symlink(): raise ValueError("unsafe ledger")
    doc=json.loads(path.read_text()); job=_job_id(doc["job_id"])
    if doc.get("schema")!="eonmedimage.ai.slurm.v1" or doc["contract"]!=contract:
        raise ValueError("ledger job identity mismatch")
    if type(timeout_s)is not int or not 1<=timeout_s<=120: raise ValueError("invalid polling timeout")
    lock=root/"POLL.lock"
    with lock.open("x") as stream: stream.write(str(os.getpid()))
    try:
        # Query only the explicit single ID. A vanished queue entry is not success.
        p=_run([sacct,"-n","-P","-X","-j",job,"-o","JobIDRaw,State,ExitCode,ElapsedRaw"],
               capture_output=True,text=True,timeout=timeout_s,check=False)
        row=parse_accounting(p.stdout,job) if p.returncode==0 else None
        if row is None or row["state"] not in _TERMINAL:
            q=_run([squeue,"-h","-j",job,"-o","%i|%T"],capture_output=True,text=True,timeout=timeout_s,check=False)
            matches=[x.split("|") for x in q.stdout.splitlines() if x.split("|")[0].strip()==job] if q.returncode==0 else []
            if len(matches)>1 or any(len(x)!=2 for x in matches): raise ValueError("ambiguous queue row")
            if matches: row={"state":_state(matches[0][1]),"source":"squeue"}
            elif row is None: row={"state":"UNKNOWN","source":"not_visible"}
        row["observed_utc"]=datetime.now(timezone.utc).isoformat()
        doc["observations"].append(row); doc["state"]=row["state"]
        _atomic(path,doc)
        return doc
    finally: lock.unlink(missing_ok=True)
