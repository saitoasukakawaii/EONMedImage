"""Continue the accepted 04L finite-window root in the native Coupler.

04M: two genuinely new phases from a detached, audited 04L candidate.
04N: repeat those new phases as two processes, restarting from the first
accepted endpoint, and independently compare every accepted ledger/state
row and final native checkpoint field. This is the original native Coupler
continuation, not an assertion that its Newton implementation uses 04L's
screened modified Newton directions.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import h5py
import numpy as np

from active_evidence_review import _inventory,_json
from active_perturbation_probe_audit import verify_prior
from active_cycle_resume import (
    _gen_files,fixture_identity,validate_payload,inventory_bounds,require_continuity)
from active_retained_ring_jacobian import manifest,OUTER,GENERATION
from active_native_ring_newton import launch
from native_1d_fork.audit import split_adapter,wrap_adapter
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.low_dimensional_state import outer_payload,zero_state,one_state
from eonmedimage.exchange.ring_restart_receipt import outer,fsi_descriptor,zero_seed_inventory
from eonmedimage.exchange.finite_window_pressure_jacobian import PORT_MAP,require
from eonmedimage.exchange.window_ring_newton import evaluate_ring,source_key

SCHEMA="eonmedimage.retained-native-ring-continuation"


def load_seed(prior,newton,expected):
    evidence=verify_prior(prior)
    generation=hashlib.sha256(json.dumps(evidence["generation_files"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    require(generation==GENERATION,"wrong original FSI generation anchor")
    r=manifest(newton,"eonmedimage.finite-window-ring-closure",expected)
    require(r["state"]=="CLOSED" and r["source_unchanged"] is True
            and r["native_checkpoint_committed"] is False
            and source_key(r)==(OUTER,GENERATION,.00625,.00625),"04L closure not qualified")
    p=np.asarray(r["candidate_pressure_pa"],float)
    matching=[]
    for root in sorted(newton.glob("candidate-*")):
        records=_json(root/"records.json")
        if {k:v["evidence_sha256"] for k,v in records.items()}==r["candidate_evidence"]:
            matching.append((root,records))
    require(len(matching)==1,"missing unique newly evaluated 04L root")
    root,records=matching[0]
    for d in PORT_MAP:
        sub=root/d
        files=_inventory(sub)
        require(files["manifest.json"]==records[d]["evidence_sha256"]
                and _json(sub/"manifest.json")=={"domain":d,"files":
                        {k:v for k,v in files.items() if k!="manifest.json"}},
                "Newton domain manifest mismatch")
    gate=evaluate_ring(records,p,source_key(r))
    require(gate["closed"] is True,"Newton native root residual failed")
    t0,held,old=outer_payload((prior/"active-window/checkpoint.txt").read_text())
    require(digest(prior/"active-window/checkpoint.txt")==OUTER,"source outer changed")
    t=t0+r["duration_s"]
    fixture=_json(prior/"active-evidence/fixture.json")
    cfg=_json(prior/"active-evidence/native/cardio1d.yaml")
    z=(root/"0D/trial/macro-final.txt").read_text(encoding="utf-8")
    zi=zero_state(z,fixture,t,p)
    policy,_=split_adapter(old[1])
    one_receipt=_json(root/"1D/trial/receipt.json")
    require([x["node"] for x in one_receipt["native_ports"]]==[1,2],"1D seed ordering")
    policy=[*policy[:3],*(format(-x["outward_work_j"],".17g") for x in one_receipt["native_ports"])]
    o=wrap_adapter(policy,(root/"1D/trial/final.txt").read_text(encoding="utf-8"))
    oi=one_state(o,cfg,t)
    fsi=(root/"3D/trial/endpoint.txt").read_text(encoding="utf-8")
    rel,descriptor=fsi_descriptor(fsi)
    _,old_descriptor=fsi_descriptor(old[2])
    row=json.loads((root/"3D/trial/trials.jsonl").read_text(encoding="utf-8"))
    native_generation="trials/"+rel
    work=root/"3D/work"
    require(row["generation"]==native_generation and descriptor["step"]==old_descriptor["step"]+1
            and descriptor["time"]==t and descriptor["signature"]==old_descriptor["signature"]
            and descriptor["dt"]==old_descriptor["dt"] and descriptor["horizon"]==old_descriptor["horizon"]
            and [v["pressure"] for v in descriptor["ports"]]==p[1:].tolist(),
            "candidate FSI descriptor differs from source or command")
    generation_files=_gen_files(work,native_generation,1,t)
    checked=_json(root/"3D/independent-audit.json")
    require(generation_files==checked["generation_files"]
            and digest(root/"3D/trial/endpoint.txt")==checked["endpoint_descriptor_sha256"],
            "candidate native generation not audited")
    for x,y in zip(descriptor["ports"],row["ports"]):
        require(x["outward_flow"]==y["outward_flow_m3_s"] and x["area"]==y["area_m2"]
                and x["outward_work"]==y["outward_work_j"]
                and x["before"]==y["volume_before_m3"] and x["after"]==y["volume_after_m3"],
                "candidate descriptor exchange differs from native receipt")
    initial,previous=inventory_bounds(prior/"active-window")
    zreceipt=_json(root/"0D/trial/receipt.json")
    require((root/"0D/source.txt").read_text(encoding="utf-8")==old[0],
            "0D candidate source checkpoint mismatch")
    _,one_source=split_adapter(old[1])
    require((root/"1D/source.txt").read_text(encoding="utf-8")==one_source,
            "1D candidate source checkpoint mismatch")
    z0,z1=zero_seed_inventory(zero_state(old[0],fixture,t0,held),zi,zreceipt)
    o0=one_state(old[1],cfg,t0)["volume_m3"]
    for actual,reported in ((o0,one_receipt["volume_before_m3"]),
                            (oi["volume_m3"],one_receipt["volume_after_m3"])):
        require(math.isfinite(reported) and
                abs(actual-reported)<=1e-18+1e-10*max(abs(actual),abs(reported)),
                "1D seed native inventory mismatch")
    begin=[z0,o0,descriptor["ports"][0]["before"]]
    final=[z1,oi["volume_m3"],descriptor["ports"][0]["after"]]
    require(max(abs(a-b) for a,b in zip(previous,begin))<=1e-11,
            "04L source inventory discontinuity")
    require(abs(math.fsum(final)-math.fsum(initial))<=fixture["max_global_inventory_drift_m3"],
            "04L candidate exceeds original cumulative inventory budget")
    cp=outer(t,p,(z,o,fsi))
    tc,pc,pl=outer_payload(cp)
    require(tc==t and np.array_equal(pc,p) and pl==[z,o,fsi],"detached outer envelope mismatch")
    return cp,work,native_generation,generation_files,initial,final


def seed_workspace(dest,seed):
    cp,work,rel,files,_,_=seed
    dest.mkdir()
    shutil.copytree(work/"partition",dest/"partition")
    target=dest/rel
    target.parent.mkdir(parents=True)
    shutil.copytree(work/rel,target)
    require(_gen_files(dest,rel,1,.0125)==files,"seed generation copy differs")
    (dest/"seed.txt").write_text(cp,encoding="utf-8")
    return digest(dest/"seed.txt"),_inventory(dest/"partition")


def run_segment(prior,exe,mpiexec,workspace,first,last,previous,fixture,identity,
                initial,prior_end):
    result=workspace/f"phase-{first:03d}-{last:03d}"
    launch([mpiexec,"-n","1",exe,prior/"active-evidence",result,workspace,
            first,last,previous],workspace/f"phase-{first:03d}-{last:03d}.log")
    meta,headers,audit=validate_payload(result,fixture,identity,first,last)
    _,end=require_continuity(initial,prior_end,result,fixture["max_global_inventory_drift_m3"])
    files=_gen_files(workspace,meta["native_generation"],1,meta["time_s"])
    tc,pc,payload=outer_payload((result/"checkpoint.txt").read_text())
    rel,desc=fsi_descriptor(payload[2])
    require(tc==meta["time_s"]==desc["time"] and "trials/"+rel==meta["native_generation"],
            "native segment generation/outer mismatch")
    return result,end,{"meta":meta,"generation_files":files,"payload_files":_inventory(result),
                       "audit":audit}


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def compare_paths(full,parts,full_workspace,split_workspace):
    """Compare all raw accepted ledgers and phase observations exactly."""
    require(lines(full/"ledger.jsonl")==sum((lines(p/"ledger.jsonl") for p in parts),[]),
            "restarted raw ledger differs from uninterrupted path")
    uninterrupted=lines(full/"state_rank0.jsonl")
    divided=[lines(p/"state_rank0.jsonl") for p in parts]
    require(all(x[0]==uninterrupted[0] for x in divided)
            and uninterrupted[1:]==sum((x[1:] for x in divided),[]),
            "restarted complete phase observations differ")
    t,p,a=outer_payload((full/"checkpoint.txt").read_text())
    tt,pp,b=outer_payload((parts[-1]/"checkpoint.txt").read_text())
    require(t==tt and np.array_equal(p,pp) and a[:2]==b[:2],
            "restarted native 0D/1D checkpoint or junction pressure differs")
    rel1,x=fsi_descriptor(a[2]);rel2,y=fsi_descriptor(b[2])
    require(x==y,"restarted FSI descriptor physical exchanges differ")
    p1=full_workspace/"trials"/rel1
    p2=split_workspace/"trials"/rel2
    _gen_files(full_workspace,"trials/"+rel1,1,t)
    _gen_files(split_workspace,"trials/"+rel2,1,t)
    with h5py.File(p1/"state_rank0.h5","r") as f,h5py.File(p2/"state_rank0.h5","r") as g:
        expected={"metadata","clock","physical","solid_displacement","reduced","rigid"}
        require(set(f)==set(g)==expected,"restart checkpoint field identity mismatch")
        for name in expected:
            require(isinstance(f.get(name,getlink=True),h5py.HardLink)
                    and isinstance(g.get(name,getlink=True),h5py.HardLink)
                    and np.isfinite(f[name][...]).all()
                    and np.array_equal(f[name][...],g[name][...]),
                    "restarted raw native field differs: "+name)
    return {"ledger_exact":True,"phase_observations_exact":True,"zero_one_payload_exact":True,
            "fsi_descriptor_exact_except_generation_path":True,"fsi_fields_exact":True,"time_s":t}


def run(prior,newton,expected,exe,mpiexec,dest):
    prior,newton=Path(prior).resolve(),Path(newton).resolve()
    exe=Path(exe).resolve();dest=Path(dest).absolute()
    require(not dest.exists() and not dest.is_symlink()
            and not any(dest.resolve().is_relative_to(x) for x in (prior,newton)),
            "new detached continuation workspace required")
    before=[_inventory(x) for x in (prior,newton)]
    seed=load_seed(prior,newton,expected)
    fixture,identity=fixture_identity(prior/"active-evidence")
    identity={**identity,"ranks":1}
    require(fixture["period_s"]==.8 and fixture["phases"]==128,"wrong bounded continuation schedule")
    dest.mkdir(parents=True)
    full=dest/"uninterrupted";split=dest/"restarted"
    full_id=seed_workspace(full,seed);split_id=seed_workspace(split,seed)
    require(full_id==split_id,"different initial continuation workspaces")
    initial,prior_end=seed[-2:]
    f,end,receipt=run_segment(prior,exe,mpiexec,full,2,4,full/"seed.txt",fixture,identity,initial,prior_end)
    a,middle,first=run_segment(prior,exe,mpiexec,split,2,3,split/"seed.txt",fixture,identity,initial,prior_end)
    accepted_files=_inventory(a)
    b,other,last=run_segment(prior,exe,mpiexec,split,3,4,a/"checkpoint.txt",fixture,identity,initial,middle)
    require(end==other and _inventory(a)==accepted_files and
            digest(full/"seed.txt")==digest(split/"seed.txt")==full_id[0] and
            _inventory(full/"partition")==_inventory(split/"partition")==full_id[1],
            "continuation or accepted seed mutated")
    for workspace in (full,split):
        require(_gen_files(workspace,seed[2],1,.0125)==seed[3],"accepted 04L seed generation changed")
    require(_gen_files(split,first["meta"]["native_generation"],1,first["meta"]["time_s"])==first["generation_files"],
            "restart source native generation mutated")
    comparison=compare_paths(f,[a,b],full,split)
    require([_inventory(x) for x in (prior,newton)]==before,"retained inputs mutated")
    report={"schema":SCHEMA,"version":1,"newton_manifest_sha256":expected,
            "seed_outer_sha256":full_id[0],"seed_generation_files":seed[3],
            "uninterrupted":receipt,"restart_segments":[first,last],"comparison":comparison,
            "native_continuation_qualified":True,"same_partition_native_restart_qualified":True,
            "instantaneous_jacobian_qualified":False,"periodic_qualified":False,
            "scope":"original pinned native Coupler; new phase 2->4, exact split 2->3->4 replay",
            "binary_sha256":digest(exe),"source_unchanged":True}
    dump_json(dest/"report.json",report)
    dump_json(dest/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(dest)})
    return {"comparison":comparison,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","newton","executable","destination"):p.add_argument(name,type=Path)
    p.add_argument("--newton-manifest",required=True)
    p.add_argument("--mpiexec",required=True)
    a=p.parse_args()
    print(json.dumps(run(a.prior,a.newton,a.newton_manifest,a.executable,a.mpiexec,a.destination),
                     indent=2,allow_nan=False))
