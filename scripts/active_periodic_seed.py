"""Seal exact restartable periodic native evidence, without a new solver run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import shutil
import tempfile

import numpy as np

from active_cycle_resume import (fixture_identity,chain,assess_prefix,lock,
                                 _files,_gen_files,GEN)
from active_evidence_review import _json,_inventory,verify
from active_torsion_audit import joined_reference
from eonmedimage.exchange.bundle import digest,dump_json

SCHEMA="eonmedimage.active-periodic-restart-seed"
LIMIT=1024**3


def _copy(src,dest):
    if src.is_symlink() or not src.is_file():
        raise ValueError("missing regular source evidence")
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest)


def _hash_concat(paths,skip_header=False):
    h=hashlib.sha256()
    for i,p in enumerate(paths):
        with p.open("rb") as f:
            if i and skip_header:f.readline()
            for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def _outer(path,fixture,ranks,time,step,relative):
    """Decode only the pinned outer/native FSI descriptor, not model internals."""
    tokens=shlex.split(path.read_text(encoding="utf-8"),comments=False,posix=True)
    if len(tokens)!=29 or tokens[:2]!=["EONCOUPLE","1"] or float(tokens[2])!=time or tokens[3:5]!=["3","3"]:
        raise ValueError("wrong complete outer checkpoint")
    expected=[("0D_to_1D",["0","0","1","0"]),("1D_to_3D",["1","1","2","0"]),("3D_to_0D",["2","1","0","1"])]
    pressure=[]
    for i,(name,ports) in enumerate(expected):
        a=tokens[5+7*i:12+7*i]
        if a[0]!=name or a[2]!="2" or a[3:]!=ports:
            raise ValueError("outer junction topology mismatch")
        pressure.append(float(a[1]))
    if not np.isfinite(pressure).all() or any(not x for x in tokens[-3:]):
        raise ValueError("invalid outer checkpoint payload")
    fsi=shlex.split(tokens[-1],comments=False,posix=True)
    if (fsi[:6]!=["EONFSI","2",str(ranks),"2","1","2"] or len(fsi)!=37+ranks
        or int(fsi[6])!=step or float(fsi[7])!=time or float(fsi[8])!=fixture["dt_s"]
        or int(fsi[9])!=fixture["cycles"]*fixture["phases"]+2 or int(fsi[10])!=ranks
        or fsi[11+ranks]!=relative or fsi[12+ranks]!="2"):
        raise ValueError("outer native generation descriptor mismatch")
    sig=[int(x) for x in fsi[11:11+ranks]]
    for i,tag in enumerate((1,2)):
        e=fsi[13+ranks+i*12:25+ranks+i*12]
        x=[float(v) for v in e[2:]]
        if e[:2]!=[str(step),str(tag)] or not np.isfinite(x).all():
            raise ValueError("native port exchange identity mismatch")
        start,end,dt,p,area,q,vol,work,old,new=x
        if (end!=time or start+dt!=end or dt<=0 or min(area,old,new)<=0
            or vol!=dt*q or work!=p*vol
            or p!=pressure[1 if tag==1 else 2]):
            raise ValueError("native port exchange does not match checkpoint clock/pressure")
    return sig,pressure


def _bind_final(archive,work,last,ident,fixture,phase,relative):
    import h5py
    root=archive/"inputs";res=archive/"results"
    joined,_=joined_reference(root)
    n=ident["global_nodes"];ranks=ident["ranks"]
    if len(joined)!=n:raise ValueError("joined reference node count mismatch")
    t=fixture["period_s"]*(phase/fixture["phases"])
    manifest=(work/relative/"manifest").read_text().split()
    step=int(manifest[2]);next_dt=float(manifest[4])
    sig,pressures=_outer(last/"checkpoint.txt",fixture,ranks,t,step,relative)
    seen=set();checkpoint_rows=[]
    for r in range(ranks):
        with h5py.File(work/"partition"/f"rank_{r}.h5","r") as h:
            for k in ("meta","node_ids","coordinates","owners"):
                if not isinstance(h.get(k,getlink=True),h5py.HardLink):raise ValueError("invalid partition dataset")
            meta=h["meta"][...];ids=h["node_ids"][...];xyz=h["coordinates"][...]
            owners=h["owners"][...]
        if (meta.shape!=(7,) or list(meta[:3])!=[2,r,ranks] or int(meta[5])!=n
            or ids.ndim!=1 or ids.dtype.kind not in "iu" or len(ids)<int(meta[3])
            or len(set(ids.tolist()))!=len(ids) or np.any(ids<1) or np.any(ids>n)
            or xyz.shape!=(3*len(ids),) or owners.shape!=ids.shape
            or not np.array_equal(xyz.reshape(-1,3),joined[ids-1])
            or np.any(owners[:int(meta[3])]!=r)):
            raise ValueError("partition and exact joined geometry differ")
        owned=int(meta[3])
        if seen.intersection(ids[:owned].tolist()):raise ValueError("duplicate partition owner")
        seen.update(ids[:owned].tolist())
        with h5py.File(work/relative/f"state_rank{r}.h5","r") as h:
            fields={"metadata","clock","reduced","physical","solid_displacement","rigid"}
            if set(h.keys())!=fields or any(not isinstance(h.get(k,getlink=True),h5py.HardLink) for k in fields):
                raise ValueError("unexpected native BE checkpoint layout")
            a={k:h[k][...] for k in fields}
        if (a["metadata"].shape!=(9,) or list(a["metadata"][:7])!=[3,r,ranks,owned,int(meta[4]),n,int(meta[6])]
            or int(a["metadata"][7])!=sig[r] or int(a["metadata"][8])!=step
            or not np.array_equal(a["clock"],[t,next_dt]) or a["physical"].shape!=(10*len(ids),)
            or a["solid_displacement"].shape!=(3*len(ids),) or a["rigid"].shape!=(2,)
            or a["reduced"].ndim!=1 or not all(np.isfinite(x).all() for x in a.values())):
            raise ValueError("native checkpoint metadata or field mismatch")
        with (res/f"state_rank{r}.jsonl").open(encoding="utf-8") as f:
            h=json.loads(next(f));row=None
            for line in f:row=json.loads(line)
        if row is None or row["phase_index"]!=phase or row["time_s"]!=t:
            raise ValueError("missing final accepted state observation")
        x=dict(zip(h["channels"],row["values"]))
        for field,kind,width in (("physical","physical",10),("solid_displacement","solid_d",3)):
            want=np.array([[x[f"3d.node.{gid}.{kind}.{c}"] for c in range(width)] for gid in ids[:owned]])
            if not np.array_equal(a[field].reshape(-1,width)[:owned],want):
                raise ValueError("final native checkpoint differs from phase observation")
        if r==0 and (not np.array_equal(a["rigid"],[x[f"3d.rigid.{i}"] for i in range(2)])
                     or pressures!=[x[f"junction.p.{i}"] for i in range(3)]):
            raise ValueError("final rigid or junction observation mismatch")
        checkpoint_rows.append(len(a["reduced"]))
    if seen!=set(range(1,n+1)):raise ValueError("incomplete partition ownership")
    return {"time_s":t,"native_step":step,"native_generation":relative,
            "partition_ranks":ranks,"reduced_local_rows":checkpoint_rows,
            "remaining_phases":fixture["cycles"]*fixture["phases"]-phase,
            "one_period_horizon_available":phase+fixture["phases"]<=fixture["cycles"]*fixture["phases"]}


def inspect(archive,work):
    """Validate complete committed chain against independently replayed archive."""
    evidence=verify(archive,require_stable=True)
    f,source=fixture_identity(archive/"inputs")
    ident=_json(work/"identity.json")
    if (ident.get("schema")!="eonmedimage.active-cycle-journal" or ident.get("version")!=1
        or not isinstance(ident.get("binary_sha256"),str) or len(ident["binary_sha256"])!=64
        or type(ident.get("ranks")) is not int or not 1<=ident["ranks"]<=128
        or any(ident.get(k)!=v for k,v in source.items())
        or not (work/"segments").is_dir()):
        raise ValueError("original journal identity incomplete")
    segments,phase,head=chain(work,ident,f)
    assessment=assess_prefix(segments,phase,ident,f)
    j=_json(archive/"results/journal-source.json")
    if (not segments or assessment["state"]!="PERIODIC_CONVERGED"
        or assessment!=j["assessment"] or head!=j["head_receipt_sha256"]
        or j["identity_sha256"]!=digest(work/"identity.json")
        or phase!=evidence["accepted_complete_cycles"]*f["phases"]):
        raise ValueError("journal does not match independently qualified periodic archive")
    results=archive/"results"
    if _hash_concat([p/"ledger.jsonl" for p in segments])!=digest(results/"ledger.jsonl"):
        raise ValueError("archived ledger not equal to committed chain")
    for r in range(ident["ranks"]):
        name=f"state_rank{r}.jsonl"
        if _hash_concat([p/name for p in segments],True)!=digest(results/name):
            raise ValueError("archived phase data not equal to committed chain")
    replay=[p/"replay.ok" for p in segments if (p/"replay.ok").is_file()]
    if not replay or digest(replay[0])!=digest(results/"replay.ok"):
        raise ValueError("archived replay marker differs")
    # Select exact committed files, not failed trials or mutable current pointers.
    selected={"identity.json":digest(work/"identity.json")}
    selected.update({"partition/"+k:v for k,v in _files(work/"partition").items()})
    for segment in segments:
        selected.update({"segments/"+segment.name+"/"+k:v for k,v in _files(segment).items()})
        rec=_json(segment/"receipt.json")
        rel=rec["native_generation"]
        if not GEN.fullmatch(rel):raise ValueError("unsafe generation path")
        for k,v in rec["generation_files"].items():
            if rel+"/"+k in selected:raise ValueError("reused committed generation")
            selected[rel+"/"+k]=v
    last=segments[-1];rec=_json(last/"receipt.json")
    binding=_bind_final(archive,work,last,ident,f,phase,rec["native_generation"])
    return {"archive_manifest_sha256":evidence["manifest_sha256"],"journal_head_sha256":head,
            "binary_sha256":ident["binary_sha256"],"accepted_phase":phase,
            "last_segment":last.name,"periodic_gate_passed":True,**binding},selected


def verify_seed(seed,expected_sha=None):
    seed=Path(seed)
    if seed.is_symlink() or {p.name for p in seed.iterdir()}!={"archive","journal","manifest.json"}:
        raise ValueError("invalid periodic seed tree")
    path=seed/"manifest.json";sha=digest(path)
    if path.is_symlink() or expected_sha is not None and sha!=expected_sha:
        raise ValueError("external seed manifest SHA-256 mismatch")
    manifest=_json(path)
    if set(manifest)!={"schema","version","binding","files"} or manifest["schema"]!=SCHEMA or type(manifest["version"]) is not int or manifest["version"]!=1:
        raise ValueError("invalid periodic seed manifest")
    if manifest["files"]!={"archive/"+k:v for k,v in _inventory(seed/"archive").items()}|{"journal/"+k:v for k,v in _inventory(seed/"journal").items()}:
        raise ValueError("seed byte inventory mismatch")
    binding,chosen=inspect(seed/"archive",seed/"journal")
    if binding!=manifest["binding"] or chosen!=_inventory(seed/"journal"):
        raise ValueError("seed binding or exact selected journal mismatch")
    if digest(path)!=sha or manifest["files"]!={"archive/"+k:v for k,v in _inventory(seed/"archive").items()}|{"journal/"+k:v for k,v in _inventory(seed/"journal").items()}:
        raise ValueError("seed changed during verification")
    return {**binding,"seed_manifest_sha256":sha,"externally_anchored":expected_sha is not None}


def seal(archive,workspace,dest,max_bytes=LIMIT):
    archive,workspace,dest=Path(archive).resolve(),Path(workspace).resolve(),Path(dest).absolute()
    if (dest.exists() or dest.is_symlink() or not workspace.is_dir()
        or any(dest.resolve().is_relative_to(p) for p in (archive,workspace))
        or type(max_bytes) is not int or not 1<=max_bytes<=LIMIT):
        raise ValueError("new bounded seed destination required")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with lock(workspace):
        if any(workspace.glob(".pending-*")):raise ValueError("unpublished attempts require diagnosis")
        if _json(workspace/"identity.json").get("workspace")!=str(workspace):
            raise ValueError("expected original live journal workspace")
        binding,chosen=inspect(archive,workspace)
        source=_inventory(archive)
        total=sum((archive/k).stat().st_size for k in source)+sum((workspace/k).stat().st_size for k in chosen)
        if total>max_bytes:raise ValueError("seed exceeds reviewed byte budget")
        with tempfile.TemporaryDirectory(prefix=".periodic-seed-",dir=dest.parent) as temp:
            stage=Path(temp)/"seed";stage.mkdir()
            files={}
            for name,root,inventory in (("archive",archive,source),("journal",workspace,chosen)):
                for k,h in inventory.items():
                    target=stage/name/k
                    _copy(root/k,target)
                    if digest(target)!=h:raise ValueError("source changed during snapshot")
                    files[name+"/"+k]=h
            dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,"binding":binding,"files":files})
            report=verify_seed(stage)
            if _inventory(archive)!=source or any(digest(workspace/k)!=h for k,h in chosen.items()):
                raise ValueError("source changed during sealing")
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            stage.rename(dest)
        return report


def stage_seed(seed,dest,expected_sha):
    seed,dest=Path(seed).resolve(),Path(dest).absolute()
    binding=verify_seed(seed,expected_sha)
    if (not binding["one_period_horizon_available"] or dest.exists() or dest.is_symlink()
        or dest.resolve().is_relative_to(seed)):
        raise ValueError("verified seed lacks remaining period or destination is unsafe")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".periodic-stage-",dir=dest.parent) as temp:
        stage=Path(temp)/"probe";stage.mkdir()
        w=stage/"workspace";w.mkdir()
        j=seed/"journal";rel=binding["native_generation"]
        shutil.copytree(j/"partition",w/"partition")
        (w/rel).parent.mkdir(parents=True)
        shutil.copytree(j/rel,w/rel)
        _copy(j/"segments"/binding["last_segment"]/"checkpoint.txt",stage/"checkpoint.txt")
        if (_files(w/"partition")!=_files(j/"partition") or
            _gen_files(w,rel,binding["partition_ranks"],binding["time_s"])!=
            _gen_files(j,rel,binding["partition_ranks"],binding["time_s"]) or
            digest(stage/"checkpoint.txt")!=digest(j/"segments"/binding["last_segment"]/"checkpoint.txt")):
            raise ValueError("staged native bytes mismatch")
        if verify_seed(seed,expected_sha)!=binding:raise ValueError("seed changed during staging")
        dump_json(stage/"seed-binding.json",binding)
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return {"state":"STAGED_NOT_PROPAGATED","seed":binding}


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("seal");s.add_argument("archive",type=Path);s.add_argument("workspace",type=Path);s.add_argument("destination",type=Path);s.add_argument("--max-bytes",type=int,default=LIMIT)
    v=sub.add_parser("verify");v.add_argument("seed",type=Path);v.add_argument("--expected-sha256")
    t=sub.add_parser("stage");t.add_argument("seed",type=Path);t.add_argument("destination",type=Path);t.add_argument("--expected-sha256",required=True)
    a=p.parse_args()
    out=(seal(a.archive,a.workspace,a.destination,a.max_bytes) if a.cmd=="seal"
        else verify_seed(a.seed,a.expected_sha256) if a.cmd=="verify"
        else stage_seed(a.seed,a.destination,a.expected_sha256))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":main()
