"""Reconstruct and audit detached low-dimensional coordinates from PR60 evidence."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from active_perturbation_probe_audit import audit as audit_axial,phase_rows,read_json
from active_torsion_audit import joined_reference
from active_evidence_review import _inventory,_json
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.low_dimensional_state import (
    LowChart,outer_payload,zero_state,one_state,zero_algebraic,zero_directional_audit)

SCHEMA="eonmedimage.retained-low-dimensional-state"
MODES=("storage","area","flow","redistribution")
AMPLITUDES=(.1,.05)


def exact(a,b,name):
    if not np.array_equal(a,b):raise ValueError("observed checkpoint mismatch: "+name)


def bind(snapshot,phase,ledger,fixture,config,nodes,first):
    time,p,payload=outer_payload((snapshot/"outer.txt").read_text(encoding="utf-8"))
    meta=read_json(snapshot/"snapshot.json")
    if meta["time_s"]!=time or meta["pressure_pa"]!=p.tolist():
        raise ValueError("outer snapshot clock/pressure mismatch")
    for i in (0,1):
        if (snapshot/f"model{i}.txt").read_text(encoding="utf-8")!=payload[i]:
            raise ValueError("model snapshot not bound to outer checkpoint")
    z=zero_state(payload[0],fixture,time,p)
    o=one_state(payload[1],config,time)
    names,values=phase_rows(phase,first,1,fixture["period_s"],fixture["phases"],config,nodes)
    lookup={n:i for i,n in enumerate(names)}
    row=values[-1]
    for label,actual in (("0d.p.",z["pressure_pa"]),("0d.v.",z["volume_m3"]),
                         ("0d.q.",z["flow_m3_s"]),("junction.p.",p),
                         (f'1d.{o["label"]}.area.',o["area_m2"]),(f'1d.{o["label"]}.flow.',o["flow_m3_s"])):
        exact(actual,np.array([row[lookup[f"{label}{i}"]] for i in range(len(actual))]),label)
    records=[json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    if not records or records[-1]["t1"]!=time or records[-1]["phase_index"]!=first+1:
        raise ValueError("snapshot is not bound to accepted ledger endpoint")
    domains=records[-1]["domains"]
    if abs(math.fsum(z["volume_m3"].tolist())-domains["0D"]["volume_after_m3"])>1e-14:
        raise ValueError("0D checkpoint inventory differs from ledger")
    if abs(o["volume_m3"]-domains["1D"]["volume_after_m3"])>1e-16+1e-10*o["volume_m3"]:
        raise ValueError("1D checkpoint inventory differs from ledger")
    exact(o["port_work_j"],np.array([x["inward_work_j"] for x in domains["1D"]["ports"]]),"1D port work")
    expected_initial=math.fsum(fixture[k]["reference_volume_m3"]+fixture[k]["compliance_m3_pa"]*fixture[k]["initial_pressure_pa"] for k in ("pump","arterial","venous"))
    if abs(z["initial_volume_m3"]-expected_initial)>1e-14:
        raise ValueError("0D initial inventory identity mismatch")
    return z,o


def observe(prior):
    prior=Path(prior).resolve()
    checked=audit_axial(prior/"prior-evidence",prior/"retained-work",prior/"probe-output")
    recorded=read_json(prior/"perturbation-audit.json")
    for k in ("source_receipt_sha256","source_generation_files","source_phase","propagated_phases","probe_files","source_unchanged"):
        if checked[k]!=recorded[k]:raise ValueError("prior native receipt identity mismatch")
    if checked["source_phase"]!=1 or checked["propagated_phases"]!=1 or not checked["source_unchanged"]:
        raise ValueError("expected qualified retained transient continuation")
    source=prior/"prior-evidence/active-evidence";probe=prior/"probe-output"
    fixture=_json(source/"fixture.json");config=_json(source/"native/cardio1d.yaml")
    points,_=joined_reference(source)
    stages={
        "source":(probe/"source",prior/"prior-evidence/active-window/state_rank0.jsonl",
                  prior/"prior-evidence/active-window/ledger.jsonl",0),
        "continued":(probe/"base/final",probe/"base/state_rank0.jsonl",probe/"base/ledger.jsonl",1)}
    stages_report={};arrays={}
    for name,(snapshot,phase,ledger,first) in stages.items():
        z,o=bind(snapshot,phase,ledger,fixture,config,len(points),first)
        chart=LowChart.build(len(o["area_m2"]),o["dx_m"])
        prefix=name+"_"
        arrays[prefix+"keys"]=np.array(chart.keys,dtype=str)
        arrays[prefix+"scales"]=chart.scales
        arrays[prefix+"inventory_gradient"]=chart.inventory_gradient
        arrays[prefix+"basis"]=chart.basis
        arrays[prefix+"storage"]=z["volume_m3"][2:]
        arrays[prefix+"area"]=o["area_m2"];arrays[prefix+"flow"]=o["flow_m3_s"]
        # Preserve every raw cache/history operand, but do not manufacture
        # replacement cache values for detached area/flow perturbations.
        for k,v in z["raw_history"].items():arrays[prefix+"0d_history_"+k]=v
        for k,v in o["raw_cache"].items():arrays[prefix+"1d_cache_"+k]=v
        arrays[prefix+"terminal_stars"]=o["terminal_stars"]
        candidates={}
        for mode in MODES:
            direction=chart.direction(mode)
            arrays[prefix+"direction_"+mode]=direction
            candidates[mode]={}
            for label,eps in zip(("full","half"),AMPLITUDES):
                report,fields=chart.pair(fixture,z["time_s"],z,o,direction,eps)
                candidates[mode][label]=report
                for arm,values in fields.items():
                    for k,v in values.items():arrays[prefix+mode+"_"+label+"_"+arm+"_"+k]=v
        original=zero_algebraic(fixture,z["time_s"],z["volume_m3"][2:],z["port_pressure_pa"])
        stages_report[name]={"time_s":z["time_s"],"zero_storage_coordinates":3,
            "one_cells":chart.cells,"one_dx_m":chart.dx_m,
            "independent_unconstrained_coordinates":len(chart.keys),
            "inventory_tangent_dimension":chart.basis.shape[1],
            "basis_orthogonality_frobenius":float(np.linalg.norm(chart.basis.T@chart.basis-np.eye(chart.basis.shape[1]))),
            "inventory_tangent_residual_m3":float(np.linalg.norm(chart.inventory_gradient@chart.basis)),
            "zero_inventory_m3":math.fsum(z["volume_m3"].tolist()),"one_inventory_m3":o["volume_m3"],
            "zero_history_sizes":z["history_sizes"],"one_cache_sizes":o["cache_sizes"],
            "source_valves":original["valves"],"candidates":candidates}
    return ({"schema":SCHEMA,"version":1,
        "prior_receipt_sha256":digest(prior/"perturbation-audit.json"),
        "original_native_generation_files":checked["source_generation_files"],
        "stages":stages_report,"amplitudes_dimensionless":list(AMPLITUDES),
        "native_checkpoint_modified":False,"native_0d_1d_fork_qualified":False,
        "complete_dae_state_qualified":False,
        "scope":"detached 0D algebraic and 1D conservative FV candidates; terminal adjacent cells held, no reconstruction cache repair or native propagation"},arrays)


def prepare(prior,dest):
    prior,dest=Path(prior).resolve(),Path(dest).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(prior):
        raise ValueError("new detached output outside retained source required")
    before=_inventory(prior)
    report,arrays=observe(prior)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".low-dimensional-",dir=dest.parent) as temp:
        stage=Path(temp)/"chart";stage.mkdir()
        np.savez_compressed(stage/"operands.npz",**arrays)
        dump_json(stage/"report.json",report)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,
             "prior_receipt_sha256":report["prior_receipt_sha256"],"files":_inventory(stage)})
        if _inventory(prior)!=before:raise ValueError("source changed during chart construction")
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest)
    return {**report,"manifest_sha256":digest(dest/"manifest.json")}



def directional_report(prior, report, arrays, manifest_sha):
    """Use freshly independently replayed operands, not an archived oracle."""
    fixture = _json(Path(prior)/"prior-evidence/active-evidence/fixture.json")
    stages = {}
    for name, stage in report["stages"].items():
        prefix = name+"_"
        v = arrays[prefix+"storage"]
        # The fixed prescribed pressures are the first two entries of
        # each independently replayed 0D algebraic candidate.
        ports = arrays[prefix+"storage_full_plus_zero_pressure_pa"][:2]
        probes = {}
        for mode in MODES:
            direction = arrays[prefix+"scales"][:3]*arrays[prefix+"direction_"+mode][:3]
            probes[mode] = {
                label: zero_directional_audit(fixture, stage["time_s"], v, ports, direction, eps)
                for label, eps in zip(("full", "half"), AMPLITUDES)}
        stages[name] = probes
    return {"schema": "eonmedimage.retained-zero-dimensional-directional-audit",
            "version": 1, "chart_manifest_sha256": manifest_sha,
            "prior_receipt_sha256": report["prior_receipt_sha256"],
            "stages": stages, "native_restart_qualified": False,
            "scope": "fixed-time and fixed-port 0D algebraic directional secants; no history, 1D or coupled return-map derivative"}


def verify(prior,dest,expected_sha=None,directional_output=None):
    dest=Path(dest)
    if dest.is_symlink() or {p.name for p in dest.iterdir()}!={"operands.npz","report.json","manifest.json"}:
        raise ValueError("invalid low-dimensional chart evidence")
    before=_inventory(dest);sha=before["manifest.json"];m=_json(dest/"manifest.json")
    if (expected_sha is not None and expected_sha!=sha or
        set(m)!={"schema","version","prior_receipt_sha256","files"} or m["schema"]!=SCHEMA or m["version"]!=1
        or m["files"]!={k:v for k,v in before.items() if k!="manifest.json"}):
        raise ValueError("chart manifest or inventory mismatch")
    report,arrays=observe(prior)
    if m["prior_receipt_sha256"]!=report["prior_receipt_sha256"]:
        raise ValueError("source evidence identity mismatch")
    old=_json(dest/"report.json")
    if old!=report:
        # The same implementation and source should give the same report
        # on this frozen audit run; no archived value is an oracle.
        raise ValueError("independent report differs from archived report")
    with np.load(dest/"operands.npz",allow_pickle=False) as data:
        if len(data.files)!=len(arrays) or set(data.files)!=set(arrays):raise ValueError("incomplete chart arrays")
        for k,v in arrays.items():
            got=data[k]
            if got.shape!=v.shape or got.dtype.kind!=v.dtype.kind:
                raise ValueError("chart operand shape/type mismatch")
            if k.endswith("_basis"):
                if (not np.isfinite(got).all() or np.linalg.norm(got.T@got-np.eye(got.shape[1]))>1e-10
                    or np.linalg.norm(got-v@(v.T@got))>1e-10):
                    raise ValueError("stored chart basis differs from independently derived subspace")
            elif not np.array_equal(got,v):raise ValueError("chart operand mismatch: "+k)
    if _inventory(dest)!=before:raise ValueError("chart changed during review")
    if directional_output is not None:
        if expected_sha is None:
            raise ValueError("externally anchored chart manifest required for directional report")
        out=Path(directional_output).absolute()
        if out.exists() or out.is_symlink() or any(out.resolve().is_relative_to(p.resolve()) for p in (Path(prior),dest)):
            raise ValueError("new directional report outside retained evidence required")
        extra=directional_report(prior,report,arrays,sha)
        encoded=json.dumps(extra,indent=2,allow_nan=False)+"\n"
        with out.open("x",encoding="utf-8") as stream:
            stream.write(encoded)
    return {**report,"manifest_sha256":sha,"independent_replay_passed":True,
            "externally_anchored":expected_sha is not None}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("prepare");a.add_argument("prior",type=Path);a.add_argument("destination",type=Path)
    a=s.add_parser("verify");a.add_argument("prior",type=Path);a.add_argument("destination",type=Path);a.add_argument("--expected-sha256");a.add_argument("--directional-output",type=Path)
    args=p.parse_args()
    print(json.dumps(prepare(args.prior,args.destination) if args.cmd=="prepare" else
        verify(args.prior,args.destination,args.expected_sha256,args.directional_output),indent=2,allow_nan=False))
