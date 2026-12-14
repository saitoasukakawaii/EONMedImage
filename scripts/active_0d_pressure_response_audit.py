"""Acquire and independently screen nine native 0D pressure-window responses."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from active_evidence_review import _inventory, _json
from active_perturbation_probe_audit import verify_prior
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.low_dimensional_state import outer_payload, zero_state
from eonmedimage.exchange.finite_window_pressure_jacobian import AMPS, paired_screen, require
from eonmedimage.exchange.native_0d_pressure_response import audit_trace, substep_times, within

SCHEMA = "eonmedimage.retained-native-0d-pressure-response"
OUTER_SHA = "31222c2eb2fd212308d8768322a38a407d2b81281f72fac9ef9be5bd72d48bbe"
GENERATION_SHA = "2d2e591cfda9054bad68acc2f6ed514d159fc6ca863db12e0b8741e18dc80516"


def run(prior, executable, destination):
    prior = Path(prior).resolve()
    executable = Path(executable).resolve()
    dest = Path(destination).absolute()
    require(not dest.exists() and not dest.is_symlink() and
            not dest.resolve().is_relative_to(prior), "new detached output required")
    before = _inventory(prior)
    evidence = verify_prior(prior)
    outer = prior/"active-window/checkpoint.txt"
    generation_sha = hashlib.sha256(json.dumps(evidence["generation_files"],
        sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
    require(digest(outer)==OUTER_SHA and generation_sha==GENERATION_SHA,
            "source differs from reviewed #96 3D window")
    t,p,payload=outer_payload(outer.read_text(encoding="utf-8"))
    fpath=prior/"active-evidence/fixture.json"
    f=_json(fpath)
    h=float(f["period_s"])*(2/float(f["phases"]))-t
    require(t==evidence["dt_s"] and h==t and h>0, "wrong retained window")
    local=p[[0,2]]
    source=zero_state(payload[0],f,t,p)
    times=substep_times(t,h,f["max_0d_substep_s"])
    dest.mkdir(parents=True)
    source_path=dest/"source.txt"
    source_path.write_text(payload[0],encoding="utf-8")
    source_sha=digest(source_path)
    samples={};cases={}
    for arm,delta in AMPS.items():
        command=local+np.asarray(delta)
        cmd=dest/(arm+".txt")
        cmd.write_text(" ".join(format(float(x),".17g") for x in (t,h,*command))+"\n",encoding="utf-8")
        out=dest/arm
        with (dest/(arm+".log")).open("w",encoding="utf-8") as log:
            subprocess.run([str(executable),str(fpath),str(source_path),str(cmd),str(out)],
                           check=True,timeout=120,stdout=log,stderr=subprocess.STDOUT)
        require(digest(source_path)==source_sha,"native trial mutated source payload")
        receipt=_json(out/"receipt.json")
        if receipt["state"]=="NATIVE_TRIAL_REJECTED":
            require(receipt=={"state":"NATIVE_TRIAL_REJECTED","source_unchanged":True}
                    and set(_inventory(out))=={"receipt.json"}, "rejected arm exposed endpoint")
            samples[arm]=None
            cases[arm]={"receipt":receipt,"pressure_pa":command.tolist()}
            continue
        require(receipt["state"]=="ACCEPTED" and receipt["source_unchanged"] is True
                and receipt["rollback_exact"] is True and receipt["trace_endpoint_exact"] is True
                and receipt["start_s"]==t and receipt["duration_s"]==h
                and receipt["end_s"]==times[-1] and receipt["substeps"]==len(times)-1
                and np.array_equal(receipt["pressure_pa"],command), "wrong native trial receipt")
        steps=[out/f"step-{i}.txt" for i in range(1,len(times))]
        require(set(_inventory(out))=={"receipt.json","macro-final.txt",*(x.name for x in steps)}
                and (out/"macro-final.txt").read_bytes()==steps[-1].read_bytes(),
                "native trace endpoint or file set mismatch")
        global_command=p.copy()
        global_command[[0,2]]=command
        endpoints=[zero_state(path.read_text(encoding="utf-8"),f,time,global_command)
                   for path,time in zip(steps,times[1:])]
        within(receipt["native_inward_m3"],receipt["trace_inward_m3"],1e-18,1e-9,
               "native macrostep/replay volume mismatch")
        checked=audit_trace(f,source,endpoints,h,command,receipt["native_inward_m3"])
        samples[arm]={"pressure_pa":command.tolist(),
                      "mean_inward_flow_m3_s":checked["mean_inward_flow_m3_s"],
                      "comparison_budget_m3_s":checked["comparison_budget_m3_s"]}
        cases[arm]={"receipt":receipt,"independent_audit":checked}
    require(_inventory(prior)==before and digest(source_path)==source_sha,
            "retained input changed")
    screen=paired_screen(samples,local,absolute_tolerance=1e-12,relative_tolerance=.05)
    record={"domain":"0D","time_level":"finite_window_mean","flow_orientation":"inward_positive",
            "source_outer_sha256":OUTER_SHA,"source_generation_sha256":generation_sha,
            "start_s":t,"duration_s":h,"held_pressure_pa":local.tolist(),"screen":screen}
    report={"schema":SCHEMA,"version":1,"record":record,"cases":cases,
            "source_generation_files":evidence["generation_files"],
            "source_generation":evidence["accepted_generation"],
            "native_binary_sha256":digest(executable),"source_payload_sha256":source_sha,
            "source_unchanged":True,"native_dae_qualified":False,
            "native_coupled_restart_qualified":False}
    dump_json(dest/"record.json",record)
    dump_json(dest/"report.json",report)
    dump_json(dest/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(dest)})
    return {"record":record,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","executable","destination"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    result=run(a.prior,a.executable,a.destination)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result["record"]["screen"]["screen_passed"]:
        raise SystemExit("0D engineering sensitivity screen did not pass; evidence retained")
