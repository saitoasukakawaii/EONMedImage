"""Diagnose retained cap projection obstructions without a native solve."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from active_ale_projection_audit import verify
from active_state_chart_audit import source_chart
from active_evidence_review import _inventory, _json
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.constraint_compatibility import diagnose_cap_constraints

SCHEMA = "eonmedimage.retained-cap-constraint-compatibility"


def run(retained, cap_evidence, destination):
    retained, cap_evidence = Path(retained).resolve(), Path(cap_evidence).resolve()
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or any(
            dest.resolve().is_relative_to(p) for p in (retained, cap_evidence)):
        raise ValueError("new output outside retained sources required")
    before = [_inventory(p) for p in (retained, cap_evidence)]
    prior, projection = retained/"prior", retained/"projection"
    anchor = _json(retained/"projection-preparation.json")["projection_manifest_sha256"]
    old = verify(prior, projection, anchor)
    chart, _, a, d, evidence = source_chart(prior)
    cap = cap_evidence/"cap-flux-projection"
    files = _inventory(cap)
    report, manifest = _json(cap/"report.json"), _json(cap/"manifest.json")
    if (set(files) != {"manifest.json","report.json","operands.npz"}
            or old["source_generation_files"] != evidence["generation_files"]
            or report.get("source_generation_files") != evidence["generation_files"]
            or report.get("source_receipt_sha256") != old["source_receipt_sha256"]
            or report.get("previous_projection_manifest_sha256") != anchor
            or report.get("schema") != "eonmedimage.retained-cap-flux-projection"
            or report.get("version") != 1
            or report.get("source_unchanged") is not True
            or report.get("native_checkpoint_modified") is not False
            or report.get("native_dae_qualified") is not False
            or manifest != {"schema":report["schema"],"version":1,
                            "previous_projection_manifest_sha256":anchor,
                            "files":{k:v for k,v in files.items() if k!="manifest.json"}}
            or _json(cap_evidence/"cap-flux-receipt.json") != {**report,"manifest_sha256":files["manifest.json"]}):
        raise ValueError("retained cap evidence identity mismatch")
    expected = {s+"_"+a for s in ("full","half") for a in ("plus","minus")}
    if set(report["cases"]) != expected:
        raise ValueError("incomplete cap arms")
    positives = {k for k,v in report["cases"].items()
                 if v["state"]=="FLUX_KINEMATIC_CORRECTION_COMPUTED"}
    with np.load(cap/"operands.npz",allow_pickle=False) as data:
        if (set(data.files) != {k+s for k in positives for s in ("_physical","_solid_displacement")}
                or report["compatible_arms"] != len(positives)):
            raise ValueError("retained cap operand mismatch")
    cfg = _json(prior/"active-evidence/ale/case.yaml")["fsi"]
    results = {}
    with np.load(projection/"operands.npz",allow_pickle=False) as data:
        for key in sorted(expected):
            na = data[key+"_physical_before_velocity_repair"]
            nd = data[key+"_solid_displacement"]
            diagnostic = diagnose_cap_constraints(chart,a,d,na,nd,cfg["density"],cfg["solid_density"])
            original = report["cases"][key]
            if key in positives:
                target = "COMPATIBLE"
            elif original.get("state") == "INCOMPATIBLE_FLUX_AND_DIVERGENCE_TARGET":
                target = {"incompatible velocity constraints":"INCOMPATIBLE_RANGE",
                          "incompatible zero constraint row":"INCOMPATIBLE_ZERO_ROW"}.get(original.get("reason"))
            else:
                target = None
            if target is None or diagnostic["state"] != target:
                raise ValueError("diagnostic disagrees with retained projection decision: "+key)
            results[key] = {"retained_decision":original["state"],**diagnostic}
    if [_inventory(p) for p in (retained,cap_evidence)] != before:
        raise ValueError("retained evidence changed")
    output = {"schema":SCHEMA,"version":1,"projection_manifest_sha256":anchor,
              "cap_manifest_sha256":files["manifest.json"],
              "source_generation_files":evidence["generation_files"],
              "cases":results,"compatible_arms":len(positives),
              "decisions_reproduced":True,"source_unchanged":True,
              "native_checkpoint_modified":False,"native_dae_qualified":False,
              "scope":"rank and range obstruction only; no relaxed or repaired candidate"}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".constraint-diagnostics-",dir=dest.parent) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        dump_json(stage/"report.json",output)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(stage)})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return {**output,"manifest_sha256":digest(dest/"manifest.json")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("retained","cap_evidence","destination"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.retained,args.cap_evidence,args.destination),indent=2,allow_nan=False))
