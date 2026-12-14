"""Offline junction diagnostics for the qualified frozen-3D joint source arms."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from active_evidence_review import _inventory, _json
from active_low_dimensional_state_audit import verify as verify_low
from active_ale_projection_audit import verify as verify_ale
from active_perturbation_probe_audit import verify_prior
from active_state_chart_audit import source_chart
from eonmedimage.exchange.ale_kinematic_projection import cap_flux_audit
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.coupling_ledger import audit_ledger
from eonmedimage.exchange.interface_flow_diagnostics import (
    compare_endpoints, endpoint_diagnostics, historical_window,
)
from eonmedimage.exchange.joint_restart import (
    audit_inventory, bind_accepted_source, domain_inventory,
)
from eonmedimage.exchange.low_dimensional_state import (
    outer_payload, one_state, zero_state, zero_algebraic,
)

SCHEMA = "eonmedimage.retained-interface-flow-diagnostics"
JOINT_SCHEMA = "eonmedimage.retained-joint-restart-candidates"
JOINT_ANCHOR = "43709ffdca413318f41e340ddaa5dc9ecb5ca81fa60423f726d1cc99c4a2fa6e"
ARMS = tuple(f"{m}_{s}_{a}" for m in ("area","flow")
             for s in ("full","half") for a in ("plus","minus"))


def run(low, ale, joint, destination):
    low,ale,joint = map(lambda p:Path(p).resolve(),(low,ale,joint))
    inputs = (low,ale,joint)
    before = [_inventory(p) for p in inputs]
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or any(dest.resolve().is_relative_to(p) for p in inputs):
        raise ValueError("new diagnostic output outside retained inputs required")
    prior = low/"prior"
    low_chart = low/"low-dimensional-chart"
    anchor = _json(low/"chart-preparation.json")["manifest_sha256"]
    low_report = verify_low(prior,low_chart,anchor)
    ale_anchor = _json(ale/"projection-preparation.json")["projection_manifest_sha256"]
    verify_ale(ale/"prior",ale/"projection",ale_anchor)
    chart,_,a,d,evidence = source_chart(ale/"prior")
    original = verify_prior(prior/"prior-evidence")
    time,pressure,payload = outer_payload(
        (prior/"probe-output/source/outer.txt").read_text(encoding="utf-8"))
    bind_accepted_source(original,evidence,time_s=time)
    if low_report["original_native_generation_files"]!=evidence["generation_files"]:
        raise ValueError("different accepted source generations")
    root = joint/"joint-restart"
    files = _inventory(root)
    manifest,report = _json(root/"manifest.json"),_json(root/"report.json")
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
    source = prior/"prior-evidence/active-evidence"
    fixture = _json(source/"fixture.json")
    config = _json(source/"native/cardio1d.yaml")
    z = zero_state(payload[0],fixture,time,pressure)
    o = one_state(payload[1],config,time)
    cap = cap_flux_audit(chart,a,d,a,d)["ports"]
    cap_q = [cap[str(i)]["accepted_outward_flux_m3_s"] for i in (1,2)]
    det = chart.coordinates(a,d)[2]
    base_inventory = domain_inventory(z["volume_m3"][2:],o["area_m2"],o["dx_m"],det)
    records = [json.loads(line) for line in
               (prior/"prior-evidence/active-window/ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    ledger = audit_ledger(records,domain_ports={"0D":[0,1],"1D":[0,1],"3D":[0,1]},
                          junctions=fixture["junctions"],abs_volume_m3=5e-13,
                          abs_pressure_pa=1e-8,abs_work_j=1e-12,
                          storage_abs_m3=1e-11,storage_relative=.03)
    if not ledger["passed"]:
        raise ValueError("accepted ledger no longer passes original gate")
    history = historical_window(records,fixture["junctions"],time)
    accepted_algebraic = zero_algebraic(fixture,time,z["volume_m3"][2:],z["port_pressure_pa"])
    native = endpoint_diagnostics(z["flow_m3_s"],o["flow_m3_s"],o["terminal_stars"],cap_q)
    baseline = endpoint_diagnostics(accepted_algebraic["flow_m3_s"],
                                    o["flow_m3_s"],o["terminal_stars"],cap_q)
    cases = {}
    with np.load(root/"operands.npz",allow_pickle=False) as data:
        expected = {"accepted_physical","accepted_solid_displacement"} | {
            f"{k}_{s}" for k in ARMS for s in ("storage_m3","area_m2","flow_m3_s")}
        if (set(data.files)!=expected or not np.array_equal(data["accepted_physical"],a)
                or not np.array_equal(data["accepted_solid_displacement"],d)):
            raise ValueError("joint operand/source identity mismatch")
        for key in ARMS:
            row = report["cases"][key]
            if (row["time_s"]!=time or row["native_coupled_restart_qualified"] is not False
                    or row["frozen_3d_candidate"]["separate_and_combined_inventory_preserved"] is not True):
                raise ValueError("invalid frozen joint case")
            storage,area,flow = (data[f"{key}_{s}"] for s in ("storage_m3","area_m2","flow_m3_s"))
            if (area.shape!=o["area_m2"].shape or flow.shape!=o["flow_m3_s"].shape
                    or not np.isfinite(flow).all()
                    or not np.array_equal(area[[0,-1]],o["area_m2"][[0,-1]])
                    or not np.array_equal(flow[[0,-1]],o["flow_m3_s"][[0,-1]])):
                raise ValueError("frozen candidate terminal adjacent fields changed")
            inv = audit_inventory(base_inventory,domain_inventory(storage,area,o["dx_m"],det))
            algebraic = zero_algebraic(fixture,time,storage,z["port_pressure_pa"])
            current = endpoint_diagnostics(algebraic["flow_m3_s"],flow,o["terminal_stars"],cap_q)
            cases[key] = {"inventory":inv,"endpoint_diagnostics":current,
                          "change_from_reconstructed_source":compare_endpoints(baseline,current),
                          "source_1d_stars_used_not_recomputed":True,
                          "candidate_0d_branch_law_reconstructed":True,
                          "new_3d_cap_solution_computed":False,
                          "native_coupled_restart_qualified":False}
    if [_inventory(p) for p in inputs]!=before:
        raise ValueError("retained interface evidence changed")
    result = {"schema":SCHEMA,"version":1,"source_time_s":time,
              "joint_manifest_sha256":JOINT_ANCHOR,
              "source_generation_files":evidence["generation_files"],
              "source_held_junction_pressures_pa":pressure.tolist(),
              "source_native_endpoint":native,
              "source_reconstructed_0d_endpoint":baseline,
              "source_reconstruction_change":compare_endpoints(native,baseline),
              "accepted_ledger_audit":ledger,"accepted_historical_integrals":history,
              "cases":cases,"candidate_count":len(cases),"source_unchanged":True,
              "instantaneous_1d_terminal_flux_reconstructed":False,
              "native_checkpoint_modified":False,"native_coupled_restart_qualified":False,
              "scope":"diagnostic only; no new boundary solve, pressure equilibration or history repair"}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".interface-flow-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        dump_json(stage/"report.json",result)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(stage)})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return {**result,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("low","ale","joint","destination"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.low,args.ale,args.joint,args.destination),indent=2,allow_nan=False))
