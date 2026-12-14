"""Screen the exact retained 3D finite-window artifact without native reruns."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from active_evidence_review import _inventory, _json
from active_cycle_resume import _gen_files
from active_perturbation_probe_audit import verify_prior
from eonmedimage.exchange.bundle import digest
from eonmedimage.exchange.low_dimensional_state import outer_payload
from eonmedimage.exchange.finite_window_pressure_jacobian import (
    AMPS, array, digest_string, paired_screen, require)

SCHEMA="eonmedimage.retained-native-3d-pressure-response"


def read_record(prior, artifact, expected_manifest, atol, rtol):
    prior,artifact=Path(prior).resolve(),Path(artifact).resolve()
    original,retained=_inventory(prior),_inventory(artifact)
    root=artifact/"pressure-output"
    files=_inventory(root)
    anchor=files["manifest.json"]
    require(anchor==digest_string(expected_manifest),"untrusted pressure response manifest")
    require(_json(root/"manifest.json")=={"schema":SCHEMA,"version":1,
                "files":{k:v for k,v in files.items() if k!="manifest.json"}},
            "pressure response package inventory mismatch")
    report=_json(root/"report.json")
    evidence=verify_prior(prior)
    stage=_json(artifact/"active-work/pressure-stage.json")
    outer=prior/"active-window/checkpoint.txt"
    t,p,payload=outer_payload(outer.read_text(encoding="utf-8"))
    local=p[[1,2]]
    h=report["response"]["duration_s"]
    require(report["schema"]==SCHEMA and report["version"]==1
            and report["source_unchanged"] is True and report["native_dae_qualified"] is False
            and report["response"]["instantaneous_jacobian_qualified"] is False
            and report["source_generation_files"]==evidence["generation_files"]==stage["generation_files"]
            and report["source_generation"]==evidence["accepted_generation"]==stage["source_generation"]
            and report["time_s"]==t==evidence["dt_s"]==stage["time_s"]
            and h==stage["duration_s"]==t
            and report["held_pressure_pa"]==local.tolist()==stage["held_pressure_pa"]
            and stage["retained_inventory"]==original
            and digest(artifact/"active-work/pressure-source.txt")==stage["payload_sha256"]
            and (artifact/"active-work/pressure-source.txt").read_text(encoding="utf-8")==payload[2]
            and digest(artifact/"active-work/pressure-command.txt")==stage["command_sha256"],
            "native pressure source/time/held command binding mismatch")
    rows=[json.loads(line) for line in (root/"trials.jsonl").read_text().splitlines()]
    require(len(rows)==len(AMPS) and {row["arm"] for row in rows}==set(AMPS)==set(report["cases"]),
            "incomplete pressure trial set")
    samples={}
    seen={evidence["accepted_generation"]}
    for raw in rows:
        key=raw["arm"];row=report["cases"][key]
        require(all(row[k]==v for k,v in raw.items()) and row["start_s"]==t
                and row["duration_s"]==h
                and np.array_equal(array(row["pressure_pa"],(2,),"command"),local+AMPS[key]),
                "retained pressure trial differs from raw receipt")
        if row["state"]=="NATIVE_TRIAL_REJECTED":
            require("generation" not in row and "ports" not in row,
                    "rejected arm exposes accepted state")
            samples[key]=None
            continue
        require(row["state"]=="ACCEPTED" and row["generation"] not in seen
                and _gen_files(artifact/"retained-work",row["generation"],1,t+h)==row["generation_files"],
                "invalid native trial generation")
        seen.add(row["generation"])
        ports=row["ports"]
        require([v["tag"] for v in ports]==[1,2],"wrong cap order")
        native=-array([v["outward_flow_m3_s"] for v in ports],(2,),"native cap flow")
        independent=array(row["independent_inward_flow_m3_s"],(2,),"independent cap flow")
        budget=1e-14+1e-9*np.maximum(abs(native),abs(independent))
        require(np.all(abs(native-independent)<=budget),"native/independent cap comparison failed")
        samples[key]={"pressure_pa":row["pressure_pa"],
                      "mean_inward_flow_m3_s":independent.tolist(),
                      "comparison_budget_m3_s":budget.tolist()}
    require(_inventory(prior)==original and _inventory(artifact)==retained,
            "retained pressure inputs mutated")
    generation_sha=hashlib.sha256(json.dumps(evidence["generation_files"],
                          sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
    return {"domain":"3D","time_level":"finite_window_mean","flow_orientation":"inward_positive",
            "source_outer_sha256":digest(outer),"source_generation_sha256":generation_sha,
            "start_s":t,"duration_s":h,"held_pressure_pa":local.tolist(),
            "producer_manifest_sha256":anchor,
            "screen":paired_screen(samples,local,absolute_tolerance=atol,relative_tolerance=rtol)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior",type=Path);p.add_argument("artifact",type=Path)
    p.add_argument("--expected-manifest-sha256",required=True)
    p.add_argument("--absolute-tolerance",required=True,type=float)
    p.add_argument("--relative-tolerance",required=True,type=float)
    a=p.parse_args()
    print(json.dumps(read_record(a.prior,a.artifact,a.expected_manifest_sha256,
                         a.absolute_tolerance,a.relative_tolerance),indent=2,allow_nan=False))
