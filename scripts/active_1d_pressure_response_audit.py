"""Acquire nine native 1D adaptive-FV responses from the screened 3D/0D source."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from active_evidence_review import _inventory, _json
from active_perturbation_probe_audit import verify_prior
from native_1d_fork.audit import split_adapter, wrap_adapter
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.low_dimensional_state import outer_payload, one_state
from eonmedimage.exchange.finite_window_pressure_jacobian import AMPS, paired_screen, require
from eonmedimage.exchange.native_1d_pressure_response import audit_window, within

SCHEMA="eonmedimage.retained-native-1d-pressure-response"
OUTER_SHA="31222c2eb2fd212308d8768322a38a407d2b81281f72fac9ef9be5bd72d48bbe"
GENERATION_SHA="2d2e591cfda9054bad68acc2f6ed514d159fc6ca863db12e0b8741e18dc80516"


def run(prior, executable, destination):
    prior, executable = Path(prior).resolve(), Path(executable).resolve()
    dest=Path(destination).absolute()
    require(not dest.exists() and not dest.is_symlink() and
            not dest.resolve().is_relative_to(prior),"new detached output required")
    before=_inventory(prior)
    evidence=verify_prior(prior)
    outer=prior/"active-window/checkpoint.txt"
    generation=hashlib.sha256(json.dumps(evidence["generation_files"],
        sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
    require(digest(outer)==OUTER_SHA and generation==GENERATION_SHA,
            "source differs from reviewed #96/#98 window")
    t,p,payload=outer_payload(outer.read_text(encoding="utf-8"))
    f=_json(prior/"active-evidence/fixture.json")
    h=float(f["period_s"])*(2/float(f["phases"]))-t
    require(t==evidence["dt_s"] and h==t and h>0,"wrong retained window")
    cfgpath=prior/"active-evidence/native/cardio1d.yaml"
    cfg=_json(cfgpath)
    local=p[:2]
    policy,native=split_adapter(payload[1])
    source=one_state(payload[1],cfg,t)
    dest.mkdir(parents=True)
    original=dest/"source-adapter.txt"
    original.write_text(payload[1],encoding="utf-8")
    nativepath=dest/"source-native.txt"
    nativepath.write_text(native,encoding="utf-8")
    source_sha=digest(nativepath)
    adapter_sha=digest(original)
    samples={};cases={};wall=None
    for arm,delta in AMPS.items():
        command=local+np.asarray(delta)
        cmd=dest/(arm+".txt")
        cmd.write_text(" ".join(format(float(x),".17g") for x in (t,h,*command))+"\n",encoding="utf-8")
        out=dest/arm
        with (dest/(arm+".log")).open("w",encoding="utf-8") as log:
            subprocess.run([str(executable),str(cfgpath),str(nativepath),str(cmd),str(out)],
                           check=True,timeout=120,stdout=log,stderr=subprocess.STDOUT)
        require(digest(nativepath)==source_sha and digest(original)==adapter_sha,
                "native trial mutated retained source payload")
        receipt=_json(out/"receipt.json")
        if receipt["state"]=="NATIVE_TRIAL_REJECTED":
            require(receipt=={"state":"NATIVE_TRIAL_REJECTED","source_unchanged":True}
                    and set(_inventory(out))=={"receipt.json"},"rejected arm exposed endpoint")
            samples[arm]=None
            cases[arm]={"receipt":receipt,"pressure_pa":command.tolist()}
            continue
        require(set(_inventory(out))=={"receipt.json","final.txt","substeps.jsonl"},
                "wrong accepted native trace inventory")
        rows=[json.loads(line) for line in (out/"substeps.jsonl").read_text(encoding="utf-8").splitlines()]
        require([x["node"] for x in receipt["native_ports"]]==[1,2],
                "wrong native endpoint work ordering")
        # Reuse the pinned parser. This is a detached adapter envelope for
        # interpreting the native checkpoint, not a coupled restart receipt.
        end_policy=[*policy[:3],*(format(-x["outward_work_j"],".17g") for x in receipt["native_ports"])]
        final=one_state(wrap_adapter(end_policy,(out/"final.txt").read_text(encoding="utf-8")),cfg,t+h)
        checked=audit_window(source,final,rows,receipt,command,h)
        if wall is None:
            wall=checked["wall_parameters"]
        require(checked["wall_parameters"]==wall,"native elastic face law changed across arms")
        spec=cfg["network"][0]
        radii=[spec["RLists"][0],spec["RLists"][-1]]
        for i,(a0,beta,rho,ext,dia) in enumerate(wall):
            within(a0,np.pi*radii[i]**2,0.,2e-12,"face reference area differs from config")
            require(rho==cfg["blood"]["rho"] and ext==spec["Pext"] and dia==spec["Pd"],
                    "face pressure datum or density differs from config")
        samples[arm]={"pressure_pa":command.tolist(),
                      "mean_inward_flow_m3_s":checked["mean_inward_flow_m3_s"],
                      "comparison_budget_m3_s":checked["comparison_budget_m3_s"]}
        cases[arm]={"receipt":receipt,"independent_audit":checked}
    require(_inventory(prior)==before and digest(nativepath)==source_sha
            and digest(original)==adapter_sha,"retained input changed")
    screen=paired_screen(samples,local,absolute_tolerance=1e-12,relative_tolerance=.05)
    record={"domain":"1D","time_level":"finite_window_mean","flow_orientation":"inward_positive",
            "source_outer_sha256":OUTER_SHA,"source_generation_sha256":generation,
            "start_s":t,"duration_s":h,"held_pressure_pa":local.tolist(),"screen":screen}
    report={"schema":SCHEMA,"version":1,"record":record,"cases":cases,
            "source_generation_files":evidence["generation_files"],
            "source_generation":evidence["accepted_generation"],
            "source_adapter_sha256":adapter_sha,"source_native_sha256":source_sha,
            "native_binary_sha256":digest(executable),"source_unchanged":True,
            "native_dae_qualified":False,"native_coupled_restart_qualified":False}
    dump_json(dest/"record.json",record)
    dump_json(dest/"report.json",report)
    dump_json(dest/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(dest)})
    return {"record":record,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("prior","executable","destination"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    result=run(a.prior,a.executable,a.destination)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result["record"]["screen"]["screen_passed"]:
        raise SystemExit("1D engineering sensitivity screen did not pass; evidence retained")
