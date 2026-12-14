"""Reuse four successful artifact runs for detached ring pressure closure."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from active_evidence_review import _inventory, _json
from active_low_dimensional_state_audit import verify as verify_low
from native_1d_fork.audit import split_adapter
from eonmedimage.exchange.bundle import dump_json, digest
from eonmedimage.exchange.frozen_ring_pressure import NAMES
from eonmedimage.exchange.interface_flow_diagnostics import verify_ring
from eonmedimage.exchange.joint_restart import audit_inventory
from eonmedimage.exchange.low_dimensional_state import outer_payload, one_state, zero_state, zero_algebraic
from eonmedimage.exchange.retained_ring_pressure import require, vector, sha256, close_flow, solve_case

SCHEMA = "eonmedimage.retained-frozen-ring-pressure"
CHART_ANCHOR = "d5cccc26b1b6ff79fac713e3d69b1d94334e03a20da7b7291044fa2ffd992d52"
JOINT_ANCHOR = "43709ffdca413318f41e340ddaa5dc9ecb5ca81fa60423f726d1cc99c4a2fa6e"
ARMS = tuple(f"{m}_{s}_{a}" for m in ("area","flow")
             for s in ("full","half") for a in ("plus","minus"))
RADII_PA = (100.,1000.,5000.)


def final_receipt(path):
    # Native initialization can precede the final JSON in the tee output.
    # Accept only the complete last object, not a substring with trailing junk.
    raw = path.read_text(encoding="utf-8").rstrip()
    if not raw.startswith("{"):
        start = raw.rfind("\n{\n")
        require(start>=0,"missing terminal JSON receipt")
        raw = raw[start+1:]
    def unique(items):
        result = {}
        for k,v in items:
            require(k not in result,"duplicate receipt JSON key")
            result[k]=v
        return result
    def invalid(value):
        raise ValueError("nonfinite receipt JSON")
    return json.loads(raw,object_pairs_hook=unique,parse_constant=invalid)


def package(root, name, receipt_name, schema, expected_sha=None):
    path = root/name
    files = _inventory(path)
    anchor = files["manifest.json"]
    manifest = _json(path/"manifest.json")
    report = _json(path/"report.json")
    require(manifest == {"schema":schema,"version":1,
                         "files":{k:v for k,v in files.items() if k!="manifest.json"}}
            and (expected_sha is None or anchor==expected_sha)
            and report["schema"]==schema and report["version"]==1
            and final_receipt(root/receipt_name)=={**report,"manifest_sha256":anchor},
            "retained package manifest or receipt mismatch: "+name)
    require(report["source_unchanged"] is True and
            report["native_coupled_restart_qualified"] is False,
            "invalid retained qualification scope: "+name)
    return report,anchor


def check_frozen_cap(endpoint, cap_outward):
    actual=vector(endpoint["signed_inward_flows"]["3D_instantaneous_cap_m3_s"],2)
    require(np.array_equal(actual,-cap_outward),"frozen 3D cap flow changed")


def check_zero_endpoint(endpoint,fixture,time,storage,ports):
    q=zero_algebraic(fixture,time,storage,ports)["flow_m3_s"]
    actual=vector(endpoint["signed_inward_flows"]["0D_instantaneous_m3_s"],2)
    require(all(close_flow(float(x),float(y)) for x,y in zip(actual,(-q[0],q[1]))),
            "retained 0D branch law differs from source-bound reconstruction")


def run(low,joint,interface,native,destination):
    inputs=tuple(Path(p).resolve() for p in (low,joint,interface,native))
    low,joint,interface,native=inputs
    dest=Path(destination).absolute()
    require(not dest.exists() and not dest.is_symlink()
            and not any(dest.resolve().is_relative_to(p) for p in inputs),
            "new detached output outside retained inputs required")
    before=[_inventory(p) for p in inputs]
    prior=low/"prior"
    require(_json(low/"chart-preparation.json")["manifest_sha256"]==CHART_ANCHOR,
            "wrong pinned low chart anchor")
    chart=verify_low(prior,low/"low-dimensional-chart",CHART_ANCHOR)
    generation=chart["original_native_generation_files"]
    time,held,payload=outer_payload((prior/"probe-output/source/outer.txt").read_text(encoding="utf-8"))
    require(chart["stages"]["source"]["time_s"]==time,"source chart time mismatch")
    fixture=_json(prior/"prior-evidence/active-evidence/fixture.json")
    config=_json(prior/"prior-evidence/active-evidence/native/cardio1d.yaml")
    verify_ring(fixture["junctions"])
    z=zero_state(payload[0],fixture,time,held)
    o=one_state(payload[1],config,time)
    _,source_native=split_adapter(payload[1])
    source_sha=hashlib.sha256(source_native.encode("utf-8")).hexdigest()
    j,jsha=package(joint,"joint-restart","joint-restart-receipt.json",
                   "eonmedimage.retained-joint-restart-candidates",JOINT_ANCHOR)
    f,fsha=package(interface,"interface-flow","interface-flow-receipt.json",
                   "eonmedimage.retained-interface-flow-diagnostics")
    n,nsha=package(native,"native-instantaneous","native-instantaneous-receipt.json",
                   "eonmedimage.retained-native-instantaneous-ports")
    require(j["accepted_time_s"]==f["source_time_s"]==time
            and j["accepted_source_generation_files"]==f["source_generation_files"]==generation
            and j["low_chart_manifest_sha256"]==n["chart_manifest_sha256"]==CHART_ANCHOR
            and n["native_fork_report_sha256"]==j["native_1d_report_sha256"]
            and f["joint_manifest_sha256"]==jsha
            and np.array_equal(vector(f["source_held_junction_pressures_pa"],3),held),
            "retained chart/generation/pressure source binding mismatch")
    require(j["native_checkpoint_modified"] is False
            and f["native_checkpoint_modified"] is False
            and f["accepted_ledger_audit"]["passed"] is True
            and n["no_time_advance"] is True
            and n["accepted_observations"]==2 and n["fork_observations"]==16
            and j["frozen_3d_candidates"]==f["candidate_count"]==len(ARMS)
            and j["perturbed_3d_candidates"]==0
            and set(j["cases"])==set(f["cases"])==set(ARMS),
            "incomplete retained frozen-ring evidence")
    expected_obs={stage+"/"+key.replace("_","-") for stage in ("source","continued")
                  for key in (*ARMS,"accepted")}
    require(set(n["cases"])==expected_obs,"incomplete native observation set")
    baseline_endpoint=f["source_reconstructed_0d_endpoint"]
    cap=-vector(baseline_endpoint["signed_inward_flows"]["3D_instantaneous_cap_m3_s"],2)
    check_zero_endpoint(baseline_endpoint,fixture,time,z["volume_m3"][2:],z["port_pressure_pa"])
    source_obs=n["cases"]["source/accepted"]
    baseline=solve_case(fixture,time,z["volume_m3"][2:],source_obs,source_sha,held,cap,RADII_PA)
    base3=float(j["cases"][ARMS[0]]["frozen_3d_candidate"]["domains"]["3D"]["accepted_m3"])
    base_inventory={"0D":math.fsum(z["volume_m3"][2:].tolist()),
                    "1D":math.fsum(float(a)*o["dx_m"] for a in o["area_m2"]),
                    "3D":base3}
    cases={}
    with np.load(joint/"joint-restart/operands.npz",allow_pickle=False) as data:
        expected={"accepted_physical","accepted_solid_displacement"} | {
            f"{k}_{s}" for k in ARMS for s in ("storage_m3","area_m2","flow_m3_s")}
        require(set(data.files)==expected and len(data.files)==len(expected),
                "unexpected joint operand set")
        for key in ARMS:
            row=j["cases"][key]
            fd=f["cases"][key]
            require(row["time_s"]==time and row["native_coupled_restart_qualified"] is False
                    and fd["native_coupled_restart_qualified"] is False
                    and row["frozen_3d_candidate"]["separate_and_combined_inventory_preserved"] is True
                    and fd["inventory"]["separate_and_combined_inventory_preserved"] is True,
                    "invalid retained joint case")
            sha0=sha256(row["native_0d_fork_sha256"])
            sha1=sha256(row["native_1d_fork_sha256"])
            v=vector(data[key+"_storage_m3"],3)
            a=vector(data[key+"_area_m2"],len(o["area_m2"]))
            q=vector(data[key+"_flow_m3_s"],len(o["flow_m3_s"]))
            require(np.all(v>0) and np.all(a>0)
                    and np.array_equal(a[[0,-1]],o["area_m2"][[0,-1]])
                    and np.array_equal(q[[0,-1]],o["flow_m3_s"][[0,-1]]),
                    "invalid conservative frozen candidate")
            inv=audit_inventory(base_inventory,{"0D":math.fsum(v.tolist()),
                                "1D":math.fsum(float(x)*o["dx_m"] for x in a),"3D":base3})
            for d in ("0D","1D","3D"):
                old=row["frozen_3d_candidate"]["domains"][d]
                independent=inv["domains"][d]
                # Retained inventories were independently reviewed by #84/#87.
                require(abs(old["accepted_m3"]-independent["accepted_m3"])<=independent["budget_m3"]
                        and abs(old["candidate_m3"]-independent["candidate_m3"])<=independent["budget_m3"],
                        "joint inventory report mismatch")
            endpoint=fd["endpoint_diagnostics"]
            check_frozen_cap(endpoint,cap)
            check_zero_endpoint(endpoint,fixture,time,v,z["port_pressure_pa"])
            obs=n["cases"]["source/"+key.replace("_","-")]
            require([x["wall_parameters"] for x in obs["ports"]]
                    ==[x["wall_parameters"] for x in source_obs["ports"]],
                    "native face wall-law identity changed")
            answer=solve_case(fixture,time,v,obs,sha1,held,cap,RADII_PA)
            delta={name:math.fsum((answer["independent_held_junctions"][name]["residual_m3_s"],
                        -baseline["independent_held_junctions"][name]["residual_m3_s"])) for name in NAMES}
            cases[key]={**answer,"native_0d_fork_sha256":sha0,"inventory":inv,
                        "held_residual_change_from_source_m3_s":delta}
    require([_inventory(p) for p in inputs]==before,"retained inputs changed")
    counts={str(radius):sum(row["pressure_budget_sweep"][i]["frozen_3d_flow_closure"]
                             for row in cases.values()) for i,radius in enumerate(RADII_PA)}
    report={"schema":SCHEMA,"version":1,"source_time_s":time,
            "source_generation_files":generation,"chart_manifest_sha256":CHART_ANCHOR,
            "joint_manifest_sha256":jsha,"interface_manifest_sha256":fsha,
            "instantaneous_manifest_sha256":nsha,"frozen_cap_outward_m3_s":cap.tolist(),
            "pressure_budgets_pa":list(RADII_PA),"source":baseline,"cases":cases,
            "candidate_count":len(cases),"closed_candidate_count_by_pressure_budget":counts,
            "source_unchanged":True,"native_checkpoint_modified":False,"history_modified":False,
            "native_coupled_restart_qualified":False,
            "scope":"frozen 3D cap and state; instantaneous flow closure only, no traction or history solve"}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".retained-ring-pressure-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        dump_json(stage/"report.json",report)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(stage)})
        require(not dest.exists() and not dest.is_symlink(),"destination already exists")
        stage.rename(dest)
    return {**report,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("low","joint","interface","native","destination"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.low,args.joint,args.interface,args.native,args.destination),
                     indent=2,allow_nan=False))
