"""Independent retained-source audit for the native isolated 0D fork."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from active_evidence_review import _inventory, _json
from active_low_dimensional_state_audit import verify
from eonmedimage.exchange.bundle import digest
from eonmedimage.exchange.low_dimensional_state import outer_payload, zero_state, zero_algebraic


def close(actual, expected, atol=0., rtol=0.):
    if (np.shape(actual) != np.shape(expected) or not np.isfinite(actual).all()
            or not np.isfinite(expected).all()
            or not np.allclose(actual, expected, atol=atol, rtol=rtol)):
        raise ValueError("independent 0D operand mismatch")


def audit(source, fork, final, candidate, fixture, trial):
    v = fork["volume_m3"][2:]
    total = math.fsum(source["volume_m3"])
    budget = 64*np.finfo(float).eps*total
    close(v, candidate, rtol=4*np.finfo(float).eps)
    if np.any(v <= 0) or abs(math.fsum(v)-total) > budget:
        raise ValueError("separate storage inventory mismatch")
    for key in ("identity", "time_s", "initial_volume_m3", "external_m3", "history_sizes"):
        if fork[key] != source[key]:
            raise ValueError("source identity/history changed: "+key)
    close(fork["port_pressure_pa"], source["port_pressure_pa"])
    for key, value in source["raw_history"].items():
        close(fork["raw_history"][key], value)
    expected = zero_algebraic(fixture, source["time_s"], v, source["port_pressure_pa"])
    close(fork["pressure_pa"], expected["pressure_pa"], atol=1e-9, rtol=1e-10)
    close(fork["flow_m3_s"], expected["flow_m3_s"], atol=1e-15, rtol=1e-10)
    if (trial["start_s"] != source["time_s"] or final["time_s"] != trial["end_s"]
            or trial["end_s"] <= trial["start_s"] or final["external_m3"] != 0
            or final["identity"] != source["identity"]
            or final["initial_volume_m3"] != source["initial_volume_m3"]):
        raise ValueError("isolated trial clock/identity mismatch")
    close(final["port_pressure_pa"], source["port_pressure_pa"], atol=1e-10)
    before, after = math.fsum(v), math.fsum(final["volume_m3"])
    close([trial["volume_before_m3"], trial["volume_after_m3"]], [before, after], atol=budget)
    h = trial["end_s"]-trial["start_s"]
    # One BE substep, so inward port quadrature is the endpoint branch
    # flow times the actual step. Proximal enters the pressure node and
    # distal leaves it; signs below are inward to the storage subsystem.
    inward = h*np.array([-final["flow_m3_s"][0], final["flow_m3_s"][1]])
    close(trial["inward_m3"], inward, atol=1e-18, rtol=1e-9)
    residual = math.fsum([after, -before, *(-inward)])
    if abs(residual)>1e-16+1e-10*before:
        raise ValueError("independent isolated trial volume imbalance")
    # Independently check each storage equation, not just global cancellation.
    q0,q1,q2,q3=final["flow_m3_s"]
    local=final["volume_m3"][2:]-v-h*np.array([q2-q3,q3-q0,q1-q2])
    close(local, np.zeros(3), atol=1e-16+1e-10*before)
    for k in ("source_and_fork_unchanged", "native_restore_exact", "rollback_exact"):
        if trial[k] is not True:
            raise ValueError("missing native receipt: "+k)
    return {"inventory_m3":before,"trial_inventory_residual_m3":residual,
            "local_be_residual_m3":local.tolist(),"valves":expected["valves"],
            "native_roundtrip_and_rollback_exact":True,"history_preserved":True}


def run(retained, executable, destination):
    retained=Path(retained).resolve();dest=Path(destination).absolute()
    executable=Path(executable).resolve()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(retained):
        raise ValueError("new output outside retained source required")
    before=_inventory(retained)
    prior=retained/"prior";chart=retained/"low-dimensional-chart"
    anchor=_json(retained/"chart-preparation.json")["manifest_sha256"]
    verify(prior,chart,anchor)
    fixture_path=prior/"prior-evidence/active-evidence/fixture.json"
    fixture=_json(fixture_path)
    stages={"source":prior/"probe-output/source","continued":prior/"probe-output/base/final"}
    dest.mkdir(parents=True)
    results={}
    with np.load(chart/"operands.npz",allow_pickle=False) as operands:
        for stage,snapshot in stages.items():
            t,p,payload=outer_payload((snapshot/"outer.txt").read_text(encoding="utf-8"))
            source=zero_state(payload[0],fixture,t,p)
            stage_dir=dest/stage;stage_dir.mkdir()
            source_path=stage_dir/"source.txt";source_path.write_text(payload[0],encoding="utf-8")
            for scale in ("full","half"):
                for arm in ("plus","minus"):
                    case=f"storage-{scale}-{arm}"
                    v=operands[f"{stage}_storage_{scale}_{arm}_storage_m3"]
                    candidate=stage_dir/(case+".txt")
                    candidate.write_text(" ".join(format(float(x),".17g") for x in (t,p[0],p[2],*v))+"\n",encoding="utf-8")
                    out=stage_dir/case
                    subprocess.run([str(executable),str(fixture_path),str(source_path),str(candidate),str(out)],check=True,timeout=60)
                    trial=_json(out/"trial.json")
                    fork=zero_state((out/"fork.txt").read_text(encoding="utf-8"),fixture,t,p)
                    final=zero_state((out/"trial-final.txt").read_text(encoding="utf-8"),fixture,trial["end_s"],p)
                    results[f"{stage}/{case}"]=audit(source,fork,final,v,fixture,trial)
    if _inventory(retained)!=before:
        raise ValueError("retained source changed")
    report={"schema":"eonmedimage.native-0d-storage-fork","version":1,
            "retained_chart_manifest_sha256":anchor,"prior_receipt_sha256":digest(prior/"perturbation-audit.json"),
            "binary_sha256":digest(executable),"cases":results,"source_unchanged":True,
            "native_0d_only":True,"coupled_dae_restart_qualified":False,"files":_inventory(dest)}
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("retained",type=Path);p.add_argument("executable",type=Path);p.add_argument("destination",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.retained,a.executable,a.destination),indent=2,allow_nan=False))
