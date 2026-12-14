"""Offline history consistency diagnostics for the eight frozen-3D joint arms."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from active_evidence_review import _inventory,_json
from active_low_dimensional_state_audit import verify as verify_low
from active_ale_projection_audit import verify as verify_ale
from active_perturbation_probe_audit import verify_prior
from active_state_chart_audit import source_chart
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.historical_restart_consistency import audit_frozen_history
from eonmedimage.exchange.joint_restart import bind_accepted_source,domain_inventory
from eonmedimage.exchange.low_dimensional_state import outer_payload,one_state,zero_state

SCHEMA="eonmedimage.retained-historical-restart-consistency"
JOINT_SCHEMA="eonmedimage.retained-joint-restart-candidates"
JOINT_ANCHOR="43709ffdca413318f41e340ddaa5dc9ecb5ca81fa60423f726d1cc99c4a2fa6e"
ARMS=tuple(f"{m}_{s}_{a}" for m in ("area","flow")
           for s in ("full","half") for a in ("plus","minus"))


def run(low,ale,joint,destination):
    low,ale,joint=map(lambda p:Path(p).resolve(),(low,ale,joint))
    inputs=(low,ale,joint)
    before=[_inventory(p) for p in inputs]
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or any(dest.resolve().is_relative_to(p) for p in inputs):
        raise ValueError("new history output outside retained inputs required")
    prior=low/"prior"
    low_chart=low/"low-dimensional-chart"
    anchor=_json(low/"chart-preparation.json")["manifest_sha256"]
    low_report=verify_low(prior,low_chart,anchor)
    ale_anchor=_json(ale/"projection-preparation.json")["projection_manifest_sha256"]
    verify_ale(ale/"prior",ale/"projection",ale_anchor)
    chart,_,physical,displacement,evidence=source_chart(ale/"prior")
    original=verify_prior(prior/"prior-evidence")
    time,pressure,payload=outer_payload(
        (prior/"probe-output/source/outer.txt").read_text(encoding="utf-8"))
    bind_accepted_source(original,evidence,time_s=time)
    if low_report["original_native_generation_files"]!=evidence["generation_files"]:
        raise ValueError("different accepted source generations")
    root=joint/"joint-restart"
    files=_inventory(root)
    manifest,report=_json(root/"manifest.json"),_json(root/"report.json")
    if (set(files)!={"manifest.json","operands.npz","report.json"}
            or files["manifest.json"]!=JOINT_ANCHOR
            or manifest!={"schema":JOINT_SCHEMA,"version":1,
                          "files":{k:v for k,v in files.items() if k!="manifest.json"}}
            or report.get("schema")!=JOINT_SCHEMA or report.get("version")!=1
            or report.get("accepted_time_s")!=time
            or report.get("accepted_source_generation_files")!=evidence["generation_files"]
            or report.get("low_chart_manifest_sha256")!=anchor
            or report.get("ale_projection_manifest_sha256")!=ale_anchor
            or report.get("source_unchanged") is not True
            or report.get("native_checkpoint_modified") is not False
            or report.get("native_coupled_restart_qualified") is not False
            or report.get("frozen_3d_candidates")!=len(ARMS)
            or report.get("perturbed_3d_candidates")!=0
            or set(report.get("cases",{}))!=set(ARMS)):
        raise ValueError("pinned frozen-3D joint evidence mismatch")
    source=prior/"prior-evidence/active-evidence"
    fixture=_json(source/"fixture.json")
    cfg=_json(source/"native/cardio1d.yaml")
    z=zero_state(payload[0],fixture,time,pressure)
    o=one_state(payload[1],cfg,time)
    det=chart.coordinates(physical,displacement)[2]
    accepted=domain_inventory(z["volume_m3"][2:],o["area_m2"],o["dx_m"],det)
    candidates={}
    with np.load(root/"operands.npz",allow_pickle=False) as data:
        expected={"accepted_physical","accepted_solid_displacement"} | {
            f"{k}_{s}" for k in ARMS for s in ("storage_m3","area_m2","flow_m3_s")}
        if (set(data.files)!=expected
                or not np.array_equal(data["accepted_physical"],physical)
                or not np.array_equal(data["accepted_solid_displacement"],displacement)):
            raise ValueError("joint operand/source identity mismatch")
        for key in ARMS:
            row=report["cases"][key]
            if (row["time_s"]!=time or row["native_coupled_restart_qualified"] is not False
                    or row["frozen_3d_candidate"]["separate_and_combined_inventory_preserved"] is not True):
                raise ValueError("invalid frozen joint candidate")
            storage,area,flow=(data[f"{key}_{s}"] for s in ("storage_m3","area_m2","flow_m3_s"))
            if (area.shape!=o["area_m2"].shape or flow.shape!=o["flow_m3_s"].shape
                    or not np.isfinite(flow).all()
                    or not np.array_equal(area[[0,-1]],o["area_m2"][[0,-1]])
                    or not np.array_equal(flow[[0,-1]],o["flow_m3_s"][[0,-1]])):
                raise ValueError("frozen candidate terminal adjacent fields changed")
            candidates[key]=domain_inventory(storage,area,o["dx_m"],det)
    ledger_path=prior/"prior-evidence/active-window/ledger.jsonl"
    records=[json.loads(s) for s in ledger_path.read_text(encoding="utf-8").splitlines()]
    history=audit_frozen_history(records,fixture["junctions"],time,accepted,candidates)
    if [_inventory(p) for p in inputs]!=before:
        raise ValueError("retained inputs changed")
    result={"schema":SCHEMA,"version":1,"source_generation_files":evidence["generation_files"],
            "historical_ledger_sha256":digest(ledger_path),
            "joint_manifest_sha256":JOINT_ANCHOR,"candidate_count":len(candidates),
            "source_unchanged":True,"native_checkpoint_modified":False,**history}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".history-consistency-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        dump_json(stage/"report.json",result)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(stage)})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return {**result,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("low","ale","joint","destination"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.low,args.ale,args.joint,args.destination),indent=2,allow_nan=False))
