"""Read-only fresh spatial port observations on qualified retained 1D states."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from active_evidence_review import _inventory,_json
from active_low_dimensional_state_audit import verify
from active_joint_restart_audit import native_report
from native_1d_fork.audit import audit_fork,split_adapter,wrap_adapter
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.instantaneous_ports import verify_observation
from eonmedimage.exchange.low_dimensional_state import outer_payload,one_state

SCHEMA="eonmedimage.retained-native-instantaneous-ports"
CHART_ANCHOR="d5cccc26b1b6ff79fac713e3d69b1d94334e03a20da7b7291044fa2ffd992d52"
ARMS=tuple(f"{m}-{s}-{a}" for m in ("area","flow")
           for s in ("full","half") for a in ("plus","minus"))


def observe(executable,cfgpath,native_path,state,pressures,work):
    work.mkdir(parents=True)
    command=work/"pressures.txt"
    command.write_text(" ".join(format(float(p),".17g") for p in pressures)+"\n",encoding="utf-8")
    out=work/"observation.json"
    result=subprocess.run([str(executable),str(cfgpath),str(native_path),str(command),str(out)],
                          capture_output=True,text=True,timeout=60)
    (work/"stdout.log").write_text(result.stdout,encoding="utf-8")
    (work/"stderr.log").write_text(result.stderr,encoding="utf-8")
    if result.returncode!=0:
        raise RuntimeError("native instantaneous observer failed: "+result.stderr)
    return verify_observation(state,_json(out),pressures)


def run(low,forks,executable,destination):
    low,forks,executable=map(lambda p:Path(p).resolve(),(low,forks,executable))
    dest=Path(destination).absolute()
    inputs=(low,forks)
    if dest.exists() or dest.is_symlink() or any(dest.resolve().is_relative_to(p) for p in inputs):
        raise ValueError("new observer output outside retained inputs required")
    before=[_inventory(p) for p in inputs]
    prior,chart=low/"prior",low/"low-dimensional-chart"
    anchor=_json(low/"chart-preparation.json")["manifest_sha256"]
    if anchor!=CHART_ANCHOR:
        raise ValueError("wrong pinned retained chart anchor")
    verify(prior,chart,anchor)
    root=forks/"native-1d-forks"
    native=native_report(root,forks/"native-1d-forks-receipt.json",
                         "eonmedimage.native-1d-interior-fork",anchor,
                         digest(prior/"perturbation-audit.json"))
    expected={stage+"/"+key for stage in ("source","continued") for key in ARMS}
    if set(native["cases"])!=expected:
        raise ValueError("incomplete native 1D fork cases")
    cfgpath=prior/"prior-evidence/active-evidence/native/cardio1d.yaml"
    cfg=_json(cfgpath)
    stages={"source":prior/"probe-output/source","continued":prior/"probe-output/base/final"}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-instantaneous-",dir=dest.parent) as tmp:
        stage_dir=Path(tmp)/"result";stage_dir.mkdir()
        cases={}
        with np.load(chart/"operands.npz",allow_pickle=False) as operands:
            for stage,snapshot in stages.items():
                t,p,payload=outer_payload((snapshot/"outer.txt").read_text(encoding="utf-8"))
                policy,bytes_=split_adapter(payload[1])
                original=root/stage/"source-native.txt"
                if original.read_text(encoding="utf-8")!=bytes_:
                    raise ValueError("native source differs from retained accepted snapshot")
                source=one_state(payload[1],cfg,t)
                base=observe(executable,cfgpath,original,source,p[:2],stage_dir/stage/"accepted")
                cases[stage+"/accepted"]={**base,"checkpoint_sha256":digest(original),
                                         "held_pressure_pa":p[:2].tolist()}
                for key in ARMS:
                    path=root/stage/key
                    fork_path=path/"fork.txt"
                    actual=one_state(wrap_adapter(policy,fork_path.read_text(encoding="utf-8")),cfg,t)
                    prefix=stage+"_"+key.replace("-","_")+"_"
                    audit_fork(source,actual,operands[prefix+"area_m2"],operands[prefix+"flow_m3_s"],
                               cfg,_json(path/"trial.json"))
                    observed=observe(executable,cfgpath,fork_path,actual,p[:2],stage_dir/stage/key)
                    delta=[]
                    for a,b in zip(base["ports"],observed["ports"]):
                        if a["wall_parameters"]!=b["wall_parameters"]:
                            raise ValueError("native face law changed across a conservative fork")
                        delta.append(b["inward_flow_m3_s"]-a["inward_flow_m3_s"])
                    cases[stage+"/"+key]={**observed,"checkpoint_sha256":digest(fork_path),
                                          "held_pressure_pa":p[:2].tolist(),
                                          "inward_flow_change_from_accepted_m3_s":delta}
        if [_inventory(p) for p in inputs]!=before:
            raise ValueError("retained inputs mutated")
        report={"schema":SCHEMA,"version":1,"chart_manifest_sha256":anchor,
                "native_fork_report_sha256":digest(root/"report.json"),
                "binary_sha256":digest(executable),"cases":cases,
                "accepted_observations":2,"fork_observations":len(cases)-2,
                "source_unchanged":True,"no_time_advance":True,
                "native_coupled_restart_qualified":False,
                "scope":"native elastic spatial reconstruction at zero Hancock predictor duration; no coupled pressure solve"}
        dump_json(stage_dir/"report.json",report)
        dump_json(stage_dir/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(stage_dir)})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage_dir.rename(dest)
    return {**report,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("low","forks","executable","destination"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.low,a.forks,a.executable,a.destination),indent=2,allow_nan=False))
