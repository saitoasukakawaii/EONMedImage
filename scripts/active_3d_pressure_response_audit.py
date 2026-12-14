"""Stage and independently audit nine new 3D pressure trials."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from active_evidence_review import _inventory, _json
from active_cycle_resume import _gen_files
from active_perturbation_probe_audit import stage_prior, h5_state
from active_state_chart_audit import source_chart
from eonmedimage.exchange.ale_kinematic_projection import cap_flux_audit
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.low_dimensional_state import outer_payload
from eonmedimage.exchange.native_3d_pressure_response import ARMS, response


def require(ok, label):
    if not ok:
        raise ValueError(label)


def source_commands(prior, evidence):
    time, p, payload = outer_payload((prior/"active-window/checkpoint.txt").read_text(encoding="utf-8"))
    f = _json(prior/"active-evidence/fixture.json")
    h = float(f["period_s"])*(2/float(f["phases"]))-time
    require(time==evidence["dt_s"] and h>0 and h==time,
            "expected retained first-phase BE source")
    return time,h,p[1:].tolist(),payload[2]


def stage(prior, work):
    prior,work=Path(prior).resolve(),Path(work).absolute()
    before=_inventory(prior)
    identity=stage_prior(prior,work)
    _,_,_,_,evidence=source_chart(prior)
    t,h,p,payload=source_commands(prior,evidence)
    (work/"pressure-source.txt").write_text(payload,encoding="utf-8")
    (work/"pressure-command.txt").write_text(" ".join(format(x,".17g") for x in (t,h,*p))+"\n",encoding="utf-8")
    result={**identity,"retained_inventory":before,"time_s":t,"duration_s":h,
            "held_pressure_pa":p,"payload_sha256":digest(work/"pressure-source.txt"),
            "command_sha256":digest(work/"pressure-command.txt")}
    require(_inventory(prior)==before,"retained evidence mutated during stage")
    dump_json(work/"pressure-stage.json",result)
    return result


def close(a,b,atol,rtol=1e-9):
    return math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol+rtol*max(abs(a),abs(b))


def audit(prior, work, output):
    prior,work,output=map(lambda p:Path(p).resolve(),(prior,work,output))
    staged=_json(work/"pressure-stage.json")
    require(_inventory(prior)==staged["retained_inventory"],"retained source inventory changed")
    chart,native,a,d,evidence=source_chart(prior)
    t,h,p,payload=source_commands(prior,evidence)
    rel=evidence["accepted_generation"]
    require(staged["source_generation"]==rel
            and staged["generation_files"]==evidence["generation_files"]
            and _gen_files(work,rel,1,t)==evidence["generation_files"]
            and staged["held_pressure_pa"]==p and staged["time_s"]==t and staged["duration_s"]==h
            and (work/"pressure-source.txt").read_text(encoding="utf-8")==payload
            and digest(work/"pressure-source.txt")==staged["payload_sha256"]
            and digest(work/"pressure-command.txt")==staged["command_sha256"],
            "staged common source identity mismatch")
    ids=[int(x) for x in (output/"node_ids.txt").read_text().split()]
    n=len(chart.points);nrows=native["native_rows"]
    require(len(ids)==n and set(ids)==set(range(1,n+1)), "wrong native partition nodes")
    order=np.argsort(ids)
    state,_=h5_state(work,rel,t,n,nrows)
    require(np.array_equal(state["physical"][order],a)
            and np.array_equal(state["solid_displacement"][order],d),
            "new partition ordering differs from retained source")
    # All cap fluxes are independently integrated from endpoint physical fields.
    V0=math.fsum((abs(chart.coordinates(a,d)[2])/6).tolist())
    rows=[json.loads(line) for line in (output/"trials.jsonl").read_text().splitlines()]
    require(len(rows)==len(ARMS) and {r["arm"] for r in rows}==set(ARMS),"incomplete trial arms")
    cases,flows={},{}
    used={rel}
    for row in rows:
        arm=row["arm"];dp=ARMS[arm];command=[x+y for x,y in zip(p,dp)]
        require(row["start_s"]==t and row["duration_s"]==h and row["pressure_pa"]==command,
                "trial command/clock mismatch")
        if row["state"]=="NATIVE_TRIAL_REJECTED":
            require("generation" not in row and "ports" not in row,"rejected trial exposes state")
            flows[arm]=None;cases[arm]=row
            continue
        require(row["state"]=="ACCEPTED" and row["generation"] not in used,
                "trial accepted-generation identity mismatch")
        used.add(row["generation"])
        end,files=h5_state(work,row["generation"],t+h,n,nrows)
        require(int(end["metadata"][8])==2 and np.array_equal(end["metadata"][:-1],state["metadata"][:-1]),
                "native endpoint identity or step mismatch")
        b,e=end["physical"][order],end["solid_displacement"][order]
        q=cap_flux_audit(chart,a,d,b,e)["ports"]
        V1=math.fsum((abs(chart.coordinates(b,e)[2])/6).tolist())
        ports=row["ports"]
        require(len(ports)==2,"incomplete native cap receipt")
        inward=[]
        for i,port in enumerate(ports):
            independent=q[str(i+1)]
            Q=independent["repaired_outward_flux_m3_s"]
            A=independent["current_area_m2"]
            require(port["tag"]==i+1
                    and close(port["area_m2"],A,1e-15)
                    and close(port["outward_flow_m3_s"],Q,1e-14)
                    and close(port["volume_before_m3"],V0,1e-15)
                    and close(port["volume_after_m3"],V1,1e-15)
                    and close(port["inward_volume_m3"],-h*Q,1e-16)
                    and close(port["outward_work_j"],command[i]*h*Q,1e-16),
                    "native endpoint cap/volume/work differs from physical field")
            inward.append(-Q)
        # Existing storage budget: do not invent a stricter ALE volume law.
        residual=V1-V0-h*math.fsum(inward)
        bound=1e-11+.03*h*math.fsum(abs(x) for x in inward)
        require(abs(residual)<=bound,"existing 3D storage gate failed")
        flows[arm]=inward
        cases[arm]={**row,"generation_files":files,"independent_inward_flow_m3_s":inward,
                    "independent_volume_before_m3":V0,"independent_volume_after_m3":V1,
                    "storage_residual_m3":residual,"storage_budget_m3":bound}
    require(_inventory(prior)==staged["retained_inventory"]
            and _gen_files(work,rel,1,t)==evidence["generation_files"],
            "common source generation mutated")
    return {"schema":"eonmedimage.retained-native-3d-pressure-response","version":1,
            "source_generation_files":evidence["generation_files"],"source_generation":rel,
            "time_s":t,"held_pressure_pa":p,"cases":cases,"source_unchanged":True,
            "response":response(flows,h),"native_dae_qualified":False}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("stage","audit"):
        cmd=sub.add_parser(mode)
        cmd.add_argument("prior",type=Path);cmd.add_argument("work",type=Path)
        if mode=="audit":cmd.add_argument("output",type=Path)
    args=p.parse_args()
    result=stage(args.prior,args.work) if args.mode=="stage" else audit(args.prior,args.work,args.output)
    if args.mode=="audit":
        report=args.output/"report.json"
        manifest=args.output/"manifest.json"
        require(not report.exists() and not report.is_symlink()
                and not manifest.exists() and not manifest.is_symlink(),
                "refuse overwrite pressure response evidence")
        dump_json(report,result)
        dump_json(manifest,{"schema":result["schema"],"version":1,
                            "files":_inventory(args.output)})
    print(json.dumps(result,indent=2,allow_nan=False))
