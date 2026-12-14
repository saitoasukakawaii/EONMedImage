"""Run and independently verify bounded native 1D forks of retained MEDIMG states."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from active_evidence_review import _inventory,_json
from eonmedimage.exchange.bundle import digest
from eonmedimage.exchange.low_dimensional_state import outer_payload,Reader,one_state


def split_adapter(text):
    r=Reader(text)
    r.expect("CARDIO1D");r.expect("1")
    policy=[r.take() for _ in range(5)]
    native=r.take();r.done()
    return policy,native


def wrap_adapter(policy,native):
    quoted='"'+native.replace('\\','\\\\').replace('"','\\"')+'"'
    return "CARDIO1D 1 "+" ".join(policy)+" "+quoted


def close(a,b,rtol=2e-12,atol=0.):
    if np.shape(a)!=np.shape(b) or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a,b,rtol=rtol,atol=atol):
        raise ValueError("native fork derived quantity differs from independent reconstruction")


def audit_fork(source,actual,area,flow,config,trial):
    if not np.array_equal(actual["area_m2"],area) or not np.array_equal(actual["flow_m3_s"],flow):
        raise ValueError("native fork FV fields differ from candidate")
    if not all(actual[k]==source[k] for k in ("time_s","dt_s","native_step","label","dx_m")):
        raise ValueError("native fork clock/grid differs")
    if not np.array_equal(actual["port_work_j"],source["port_work_j"]):
        raise ValueError("native historical port work changed")
    old=source["raw_cache"]; new=actual["raw_cache"]
    if old.keys()!=new.keys():
        raise ValueError("native cache names changed")
    for k in old:
        if k not in ("velocity","wave_speed") and not np.array_equal(old[k],new[k]):
            raise ValueError("native historical cache changed: "+k)
    keep=[0,1,2,3,5]
    if not np.array_equal(actual["terminal_stars"][keep],source["terminal_stars"][keep]):
        raise ValueError("native historical terminal/C0D state changed")
    if not np.array_equal(area[[0,-1]],source["area_m2"][[0,-1]]) or not np.array_equal(flow[[0,-1]],source["flow_m3_s"][[0,-1]]):
        raise ValueError("terminal cells changed")
    # For the elastic arterial wall law c(A) proportional to A**(1/4),
    # the ratio cancels the immutable reference area and beta. This
    # checks the update independently of the native C++ fork method.
    if config["network"][0].get("vesselType","artery").lower()!="artery":
        raise ValueError("unsupported retained wall law")
    u=flow/area
    c=old["wave_speed"]*(area/source["area_m2"])**.25
    if np.any(c<=0) or np.any(np.abs(u)>=c):
        raise ValueError("non-subcritical reconstructed state")
    close(old["velocity"],source["flow_m3_s"]/source["area_m2"],atol=1e-15)
    close(new["velocity"],u,atol=1e-15)
    close(new["wave_speed"],c)
    maxspeed=float(np.max(np.abs(u)+c))
    close(actual["terminal_stars"][4],maxspeed)
    close(actual["max_dt_s"],float(config["solver"].get("Ccfl",.9))*actual["dx_m"]/maxspeed)
    volume=math.fsum((area*actual["dx_m"]).tolist())
    budget=64*np.finfo(float).eps*source["volume_m3"]
    if abs(actual["volume_m3"]-volume)>budget or abs(volume-source["volume_m3"])>budget:
        raise ValueError("independent 1D inventory mismatch")
    if trial["start_s"]!=source["time_s"] or trial["end_s"]<=trial["start_s"] or trial["substeps"]<1:
        raise ValueError("new 1D trial clock invalid")
    if trial["volume_before_m3"]!=actual["volume_m3"] or not trial["rollback_exact"] or not trial["native_restore_exact"]:
        raise ValueError("native trial/restore receipt mismatch")
    residual=math.fsum([trial["volume_after_m3"],-trial["volume_before_m3"],trial["outward_volume_m3"]])
    if not all(math.isfinite(float(trial[k])) for k in ("start_s","end_s","volume_before_m3","volume_after_m3","outward_volume_m3","volume_residual_m3")):
        raise ValueError("nonfinite trial receipt")
    if abs(residual)>1e-18+1e-10*volume or abs(residual-trial["volume_residual_m3"])>budget:
        raise ValueError("independent 1D trial inventory mismatch")
    return {"volume_m3":volume,"max_characteristic_speed_m_s":maxspeed,
            "max_dt_s":actual["max_dt_s"],"trial_inventory_residual_m3":residual,
            "previous_step_caches_preserved":True,"terminal_adjacent_cells_unchanged":True,
            "native_roundtrip_and_trial_rollback_exact":True}


def run(retained,executable,dest):
    from active_low_dimensional_state_audit import verify
    retained=Path(retained).resolve();dest=Path(dest).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(retained):
        raise ValueError("new output outside source required")
    before=_inventory(retained)
    prior=retained/"prior";chart=retained/"low-dimensional-chart"
    anchored=_json(retained/"chart-preparation.json")["manifest_sha256"]
    verify(prior,chart,anchored)
    cfgpath=prior/"prior-evidence/active-evidence/native/cardio1d.yaml"
    config=_json(cfgpath)
    dest.mkdir(parents=True)
    stages={"source":prior/"probe-output/source","continued":prior/"probe-output/base/final"}
    results={}
    with np.load(chart/"operands.npz",allow_pickle=False) as operands:
        for stage,snapshot in stages.items():
            t,p,payload=outer_payload((snapshot/"outer.txt").read_text(encoding="utf-8"))
            policy,native=split_adapter(payload[1])
            source=one_state(payload[1],config,t)
            stage_dir=dest/stage;stage_dir.mkdir()
            native_path=stage_dir/"source-native.txt"
            native_path.write_text(native,encoding="utf-8")
            for mode in ("area","flow"):
                for scale in ("full","half"):
                    for arm in ("plus","minus"):
                        key=f"{stage}_{mode}_{scale}_{arm}_"
                        a=operands[key+"area_m2"];q=operands[key+"flow_m3_s"]
                        case=f"{mode}-{scale}-{arm}"
                        candidate=stage_dir/(case+".txt")
                        candidate.write_text(f"{len(a)} {p[0]:.17g} {p[1]:.17g}\n"+"".join(
                            f"{x:.17g} {y:.17g}\n" for x,y in zip(a,q)),encoding="utf-8")
                        out=stage_dir/case
                        subprocess.run([str(Path(executable).resolve()),str(cfgpath),str(native_path),str(candidate),str(out)],
                                       check=True,timeout=60)
                        actual=one_state(wrap_adapter(policy,(out/"fork.txt").read_text(encoding="utf-8")),config,t)
                        results[f"{stage}/{case}"]=audit_fork(source,actual,a,q,config,_json(out/"trial.json"))
    if _inventory(retained)!=before:
        raise ValueError("retained source modified")
    report={"schema":"eonmedimage.native-1d-interior-fork","version":1,
            "retained_chart_manifest_sha256":anchored,
            "prior_receipt_sha256":digest(prior/"perturbation-audit.json"),
            "cases":results,"source_unchanged":True,
            "native_1d_only":True,"coupled_dae_restart_qualified":False,
            "files":_inventory(dest)}
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("retained",type=Path);p.add_argument("executable",type=Path);p.add_argument("destination",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.retained,a.executable,a.destination),indent=2,allow_nan=False))
