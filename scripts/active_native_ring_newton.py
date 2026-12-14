"""Run genuinely new native candidate pressure windows from one immutable source.

The baseline and Jacobian come from the offline 04K artifact. Each new
candidate is evaluated by all three native executables, then independently
audited. No native checkpoint is published as a coupled accepted state.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from active_evidence_review import _inventory,_json
from active_perturbation_probe_audit import verify_prior,h5_state
from active_state_chart_audit import source_chart
from active_3d_pressure_response_audit import stage,close
from native_1d_fork.audit import split_adapter,wrap_adapter
from active_retained_ring_jacobian import manifest, OUTER, GENERATION
from eonmedimage.exchange.ale_kinematic_projection import cap_flux_audit
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.low_dimensional_state import outer_payload,zero_state,one_state
from eonmedimage.exchange.native_0d_pressure_response import audit_trace,substep_times
from eonmedimage.exchange.finite_window_pressure_jacobian import PORT_MAP,require
from eonmedimage.exchange.window_ring_newton import solve_window,source_key


def launch(args,log):
    env=os.environ.copy()
    native_lib=env.get("MEDIMG_NATIVE_LD_LIBRARY_PATH")
    if native_lib:env["LD_LIBRARY_PATH"]=native_lib
    with log.open("x",encoding="utf-8") as out:
        subprocess.run([str(x) for x in args],stdout=out,stderr=subprocess.STDOUT,
                       check=True,timeout=300,env=env)


def command(path,values):
    path.write_text(" ".join(format(float(x),".17g") for x in values)+"\n",encoding="utf-8")


def low_candidate(prior,domain,exe,root,t,h,p,payload,held):
    from eonmedimage.exchange.native_1d_pressure_response import audit_window
    local=p[list(PORT_MAP[domain])]
    command(root/"command.txt",(t,h,*local))
    if domain=="0D":
        fpath=prior/"active-evidence/fixture.json"
        f=_json(fpath)
        src=payload[0]
        original=zero_state(src,f,t,held)
        times=substep_times(t,h,f["max_0d_substep_s"])
    else:
        fpath=prior/"active-evidence/native/cardio1d.yaml"
        cfg=_json(fpath)
        policy,src=split_adapter(payload[1])
        original=one_state(payload[1],cfg,t)
    (root/"source.txt").write_text(src,encoding="utf-8")
    before=digest(root/"source.txt")
    out=root/"trial"
    launch([exe,fpath,root/"source.txt",root/"command.txt",out],root/"native.log")
    require(digest(root/"source.txt")==before,"candidate source bytes changed")
    receipt=_json(out/"receipt.json")
    if receipt["state"]=="NATIVE_TRIAL_REJECTED":
        require(receipt=={"state":"NATIVE_TRIAL_REJECTED","source_unchanged":True}
                and set(_inventory(out))=={"receipt.json"},"rejected trial exposed endpoint")
        return None
    require(receipt["state"]=="ACCEPTED" and receipt["source_unchanged"] is True
            and receipt["start_s"]==t and receipt["duration_s"]==h
            and receipt["end_s"]==t+h and np.array_equal(receipt["pressure_pa"],local),
            "native candidate receipt mismatch")
    if domain=="0D":
        paths=[out/f"step-{i}.txt" for i in range(1,len(times))]
        require(receipt["rollback_exact"] is True and receipt["trace_endpoint_exact"] is True
                and receipt["substeps"]==len(times)-1
                and (out/"macro-final.txt").read_bytes()==paths[-1].read_bytes(),
                "0D candidate trace or rollback mismatch")
        ends=[zero_state(x.read_text(encoding="utf-8"),f,ti,p)
              for x,ti in zip(paths,times[1:])]
        return audit_trace(f,original,ends,h,local,receipt["native_inward_m3"])
    rows=[json.loads(x) for x in (out/"substeps.jsonl").read_text().splitlines()]
    require([x["node"] for x in receipt["native_ports"]]==[1,2],"native 1D port order")
    end_policy=[*policy[:3],*(format(-x["outward_work_j"],".17g") for x in receipt["native_ports"])]
    final=one_state(wrap_adapter(end_policy,(out/"final.txt").read_text(encoding="utf-8")),cfg,t+h)
    return audit_window(original,final,rows,receipt,local,h)


def three_candidate(prior,exe,mpiexec,root,t,h,p):
    work=root/"work"
    staged=stage(prior,work)
    chart,native,a,d,evidence=source_chart(prior)
    local=p[1:]
    command(root/"command.txt",local)
    out=root/"trial"
    launch([mpiexec,"-n","1",exe,prior/"active-evidence",work,out,root/"command.txt"],
           root/"native.log")
    rows=[json.loads(x) for x in (out/"trials.jsonl").read_text().splitlines()]
    require(len(rows)==1,"wrong 3D candidate count")
    row=rows[0]
    require(row["arm"]=="candidate" and row["start_s"]==t and row["duration_s"]==h
            and np.array_equal(row["pressure_pa"],local),"wrong 3D candidate command")
    rel=evidence["accepted_generation"]
    ids=[int(x) for x in (out/"node_ids.txt").read_text().split()]
    n=len(chart.points);nrows=native["native_rows"]
    require(len(ids)==n and set(ids)==set(range(1,n+1)),"wrong partition node identity")
    order=np.argsort(ids)
    state,files=h5_state(work,rel,t,n,nrows)
    require(files==evidence["generation_files"]==staged["generation_files"]
            and np.array_equal(state["physical"][order],a)
            and np.array_equal(state["solid_displacement"][order],d),"source 3D generation changed")
    if row["state"]=="NATIVE_TRIAL_REJECTED":
        require("generation" not in row and "ports" not in row and not (out/"endpoint.txt").exists(),
                "rejected native 3D trial exposed accepted endpoint")
        return None
    require(row["state"]=="ACCEPTED" and row["generation"]!=rel and (out/"endpoint.txt").is_file(),
            "native 3D endpoint missing")
    endpoint,files=h5_state(work,row["generation"],t+h,n,nrows)
    require(int(endpoint["metadata"][8])==2 and
            np.array_equal(endpoint["metadata"][:-1],state["metadata"][:-1]),"native 3D step identity")
    b,e=endpoint["physical"][order],endpoint["solid_displacement"][order]
    q=cap_flux_audit(chart,a,d,b,e)["ports"]
    V0=math.fsum((abs(chart.coordinates(a,d)[2])/6).tolist())
    V1=math.fsum((abs(chart.coordinates(b,e)[2])/6).tolist())
    inward=[];scale=[]
    require(len(row["ports"])==2,"wrong 3D port count")
    for i,port in enumerate(row["ports"]):
        independent=q[str(i+1)]
        Q=independent["repaired_outward_flux_m3_s"]
        require(port["tag"]==i+1 and close(port["area_m2"],independent["current_area_m2"],1e-15)
                and close(port["outward_flow_m3_s"],Q,1e-14)
                and close(port["volume_before_m3"],V0,1e-15)
                and close(port["volume_after_m3"],V1,1e-15)
                and close(port["inward_volume_m3"],-h*Q,1e-16)
                and close(port["outward_work_j"],local[i]*h*Q,1e-16),
                "3D candidate flux/work/inventory mismatch")
        inward.append(-Q)
        scale.append(1e-14+1e-9*max(abs(Q),abs(port["outward_flow_m3_s"])))
    residual=V1-V0-h*math.fsum(inward)
    bound=1e-11+.03*h*math.fsum(abs(x) for x in inward)
    require(abs(residual)<=bound,"3D candidate storage gate failed")
    return {"mean_inward_flow_m3_s":inward,"comparison_budget_m3_s":scale,
            "inventory_residual_m3":residual,"inventory_budget_m3":bound,
            "generation_files":files,"endpoint_descriptor_sha256":digest(out/"endpoint.txt")}


def run(prior,assembly,expected,zero,one,three,mpiexec,dest,radius):
    prior,assembly=Path(prior).resolve(),Path(assembly).resolve()
    exes={k:Path(v).resolve() for k,v in (("0D",zero),("1D",one),("3D",three))}
    dest=Path(dest).absolute()
    require(not dest.exists() and not dest.is_symlink()
            and not any(dest.resolve().is_relative_to(x) for x in (prior,assembly)),
            "new detached Newton workspace required")
    before=[_inventory(x) for x in (prior,assembly)]
    report=manifest(assembly,"eonmedimage.retained-native-ring-jacobian",expected)
    require(report["source_unchanged"] is True and report["native_runs_performed"]==0,
            "unqualified 04K source")
    evidence=verify_prior(prior)
    t,held,payload=outer_payload((prior/"active-window/checkpoint.txt").read_text())
    anchor=source_key(report["assembly"])
    require(anchor==(OUTER,GENERATION,t,t)
            and digest(prior/"active-window/checkpoint.txt")==OUTER
            and t==evidence["dt_s"] and np.array_equal(held,report["assembly"]["held_pressure_pa"]),
            "Newton source identity mismatch")
    dest.mkdir(parents=True)
    counter=0
    def evaluate(p):
        nonlocal counter
        counter+=1
        root=dest/f"candidate-{counter:04d}";root.mkdir()
        records={}
        for domain in PORT_MAP:
            sub=root/domain;sub.mkdir()
            checked=(three_candidate(prior,exes[domain],mpiexec,sub,t,t,p) if domain=="3D" else
                     low_candidate(prior,domain,exes[domain],sub,t,t,p,payload,held))
            if checked is not None:dump_json(sub/"independent-audit.json",checked)
            dump_json(sub/"manifest.json",{"domain":domain,"files":_inventory(sub)})
            records[domain]={"domain":domain,"time_level":"finite_window_mean",
                "flow_orientation":"inward_positive","source_outer_sha256":OUTER,
                "source_generation_sha256":GENERATION,"start_s":t,"duration_s":t,
                "held_pressure_pa":p[list(PORT_MAP[domain])].tolist(),
                "state":"ACCEPTED" if checked is not None else "NATIVE_TRIAL_REJECTED",
                "evidence_sha256":digest(sub/"manifest.json")}
            if checked is not None:
                records[domain].update({k:checked[k] for k in
                    ("mean_inward_flow_m3_s","comparison_budget_m3_s")})
        dump_json(root/"records.json",records)
        require([_inventory(x) for x in (prior,assembly)]==before,"Newton source mutated")
        return records
    solved=solve_window(report["records"],report["baseline"],held,evaluate,radius_pa=radius)
    require([_inventory(x) for x in (prior,assembly)]==before,"retained source mutated")
    result={**solved,"assembly_manifest_sha256":expected,
            "native_candidate_evaluations":counter,"source_unchanged":True,
            "native_binary_sha256":{k:digest(v) for k,v in exes.items()}}
    dump_json(dest/"report.json",result)
    dump_json(dest/"manifest.json",{"schema":result["schema"],"version":1,"files":_inventory(dest)})
    return {"report":result,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("prior","assembly","zero","one","three","destination"):
        p.add_argument(key,type=Path)
    p.add_argument("--assembly-manifest",required=True)
    p.add_argument("--mpiexec",required=True)
    p.add_argument("--radius-pa",type=float,default=.25)
    a=p.parse_args()
    out=run(a.prior,a.assembly,a.assembly_manifest,a.zero,a.one,a.three,a.mpiexec,a.destination,a.radius_pa)
    print(json.dumps(out,indent=2,allow_nan=False))
    if out["report"]["state"]!="CLOSED":raise SystemExit("native closure not accepted; evidence retained")
