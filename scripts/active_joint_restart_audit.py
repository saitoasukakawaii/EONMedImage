"""Compose retained source-stage forks without rerunning native simulations.

No outer checkpoint is created. A rejected 3D arm remains a negative record.
"""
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
from native_0d_fork.audit import audit as audit_zero
from native_1d_fork.audit import audit_fork, split_adapter, wrap_adapter
from eonmedimage.exchange.ale_kinematic_projection import (
    accepted_coordinates, cap_flux_audit, velocity_constraints)
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.joint_restart import (
    audit_inventory, bind_accepted_source, domain_inventory)
from eonmedimage.exchange.low_dimensional_state import outer_payload, one_state, zero_state

SCHEMA = "eonmedimage.retained-joint-restart-candidates"
SCALES = ("full", "half")
SIGNS = ("plus", "minus")


def native_report(root, receipt, schema, anchor, prior_sha):
    before = _inventory(root)
    report = _json(root/"report.json")
    if (report != _json(receipt) or report.get("schema") != schema
            or report.get("version") != 1
            or report.get("retained_chart_manifest_sha256") != anchor
            or report.get("prior_receipt_sha256") != prior_sha
            or report.get("source_unchanged") is not True
            or report.get("coupled_dae_restart_qualified") is not False
            or report.get("files") != {k:v for k,v in before.items() if k != "report.json"}):
        raise ValueError("native retained fork receipt/inventory mismatch: " + schema)
    return report


def cap_report(root, receipt, anchor, source_sha, generation):
    before = _inventory(root)
    report = _json(root/"report.json")
    manifest = _json(root/"manifest.json")
    if (set(before) != {"report.json", "manifest.json", "operands.npz"}
            or report.get("schema") != "eonmedimage.retained-cap-flux-projection"
            or report.get("version") != 1
            or report.get("source_receipt_sha256") != source_sha
            or report.get("source_generation_files") != generation
            or report.get("previous_projection_manifest_sha256") != anchor
            or report.get("source_unchanged") is not True
            or report.get("native_dae_qualified") is not False
            or report.get("native_checkpoint_modified") is not False
            or manifest != {"schema":report["schema"], "version":1,
                           "previous_projection_manifest_sha256":anchor,
                           "files":{k:v for k,v in before.items() if k != "manifest.json"}}
            or _json(receipt) != {**report, "manifest_sha256":before["manifest.json"]}):
        raise ValueError("retained cap receipt/manifest mismatch")
    return report


def verify_cap_candidates(report, data):
    cases = report["cases"]
    expected = {s+"_"+a for s in SCALES for a in SIGNS}
    if set(cases) != expected:
        raise ValueError("incomplete retained cap arms")
    accepted = set()
    for key, case in cases.items():
        if case["state"] == "FLUX_KINEMATIC_CORRECTION_COMPUTED":
            accepted.add(key)
        elif (case["state"] != "INCOMPATIBLE_FLUX_AND_DIVERGENCE_TARGET"
              or case.get("reason") not in ("incompatible velocity constraints",
                                            "incompatible zero constraint row")):
            raise ValueError("unrecognized cap arm result")
    arrays = {k+suffix for k in accepted for suffix in ("_physical", "_solid_displacement")}
    if set(data.files) != arrays or report["compatible_arms"] != len(accepted):
        raise ValueError("retained cap arms/operands mismatch")
    return accepted


def verify_geometry(chart, a, d, candidate, disp, target, target_disp):
    if (not np.array_equal(candidate[:,3:7], target[:,3:7])
            or not np.array_equal(disp, target_disp)):
        raise ValueError("cap repair changed pressure or geometry target")
    v, _ = accepted_coordinates(chart, a, d)
    w, _ = accepted_coordinates(chart, candidate, disp)
    A0, _ = velocity_constraints(chart, a, d)
    A1, _ = velocity_constraints(chart, candidate, disp)
    # Independent check on the actual field, not the production residual.
    defect = np.abs(A1@w-A0@v)
    scale = np.maximum(np.abs(A0)@np.abs(v), np.abs(A1)@np.abs(w))
    rounding = 64*np.finfo(float).eps*np.linalg.norm(A1, axis=1)*np.linalg.norm(w-v)
    if not np.isfinite(defect).all() or np.any(defect > 5e-9*scale+rounding):
        raise ValueError("joint cell divergence mismatch")
    audit = cap_flux_audit(chart, a, d, candidate, disp)
    # Verify each cap separately with the existing independent P1 quadrature;
    # physical triangle areas times maximum absolute cap velocity set the scale.
    for tag, faces in chart.cap.items():
        p = audit["ports"][str(tag)]
        nodes = np.unique(faces)
        scale = max(p["accepted_area_m2"]*float(np.max(np.abs(a[nodes,0]))),
                    p["current_area_m2"]*float(np.max(np.abs(candidate[nodes,0]))))
        rounding = 64*np.finfo(float).eps*p["current_area_m2"]*np.linalg.norm(w-v)
        if abs(p["total_flux_change_m3_s"]) > 5e-9*scale+rounding:
            raise ValueError("joint individual cap flux mismatch")
    return chart.coordinates(candidate, disp)[2]


def run(low, ale, native0, native1, cap, destination):
    low, ale, native0, native1, cap = map(lambda p: Path(p).resolve(),
                                           (low, ale, native0, native1, cap))
    inputs = (low, ale, native0, native1, cap)
    before = [_inventory(p) for p in inputs]
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or any(dest.resolve().is_relative_to(p) for p in inputs):
        raise ValueError("new joint output outside retained inputs required")
    prior = low/"prior"
    low_chart = low/"low-dimensional-chart"
    anchor = _json(low/"chart-preparation.json")["manifest_sha256"]
    low_report = verify_low(prior, low_chart, anchor)
    previous = ale/"projection"
    ale_anchor = _json(ale/"projection-preparation.json")["projection_manifest_sha256"]
    verify_ale(ale/"prior", previous, ale_anchor)
    chart, _, a, d, evidence = source_chart(ale/"prior")
    original = verify_prior(prior/"prior-evidence")
    snapshot = prior/"probe-output/source"
    time, pressure, payload = outer_payload((snapshot/"outer.txt").read_text(encoding="utf-8"))
    bind_accepted_source(original, evidence, time_s=time)
    if low_report["original_native_generation_files"] != evidence["generation_files"]:
        raise ValueError("low chart not bound to common accepted generation")
    fixture = _json(prior/"prior-evidence/active-evidence/fixture.json")
    config = _json(prior/"prior-evidence/active-evidence/native/cardio1d.yaml")
    z = zero_state(payload[0], fixture, time, pressure)
    o = one_state(payload[1], config, time)
    policy, native = split_adapter(payload[1])
    r0, r1, rc = native0/"native-0d-forks", native1/"native-1d-forks", cap/"cap-flux-projection"
    prior_sha = digest(prior/"perturbation-audit.json")
    rep0 = native_report(r0, native0/"native-0d-receipt.json",
                         "eonmedimage.native-0d-storage-fork", anchor, prior_sha)
    rep1 = native_report(r1, native1/"native-1d-forks-receipt.json",
                         "eonmedimage.native-1d-interior-fork", anchor, prior_sha)
    cap_rep = cap_report(rc, cap/"cap-flux-receipt.json", ale_anchor,
                         digest(ale/"prior/axial-audit.json"), evidence["generation_files"])
    if ((r0/"source/source.txt").read_text(encoding="utf-8") != payload[0]
            or (r1/"source/source-native.txt").read_text(encoding="utf-8") != native):
        raise ValueError("native fork source payload differs from accepted outer snapshot")
    det = chart.coordinates(a,d)[2]
    base = domain_inventory(z["volume_m3"][2:], o["area_m2"], o["dx_m"], det)
    results, arrays = {}, {"accepted_physical":a, "accepted_solid_displacement":d}
    with np.load(low_chart/"operands.npz", allow_pickle=False) as low_data, \
            np.load(previous/"operands.npz", allow_pickle=False) as ale_data, \
            np.load(rc/"operands.npz", allow_pickle=False) as cap_data:
        compatible = verify_cap_candidates(cap_rep, cap_data)
        for scale in SCALES:
            for sign in SIGNS:
                arm = scale+"_"+sign
                name0 = "storage-"+scale+"-"+sign
                p0 = r0/"source"/name0
                if "source/"+name0 not in rep0["cases"]:
                    raise ValueError("missing qualified 0D fork")
                t0 = _json(p0/"trial.json")
                zfork = zero_state((p0/"fork.txt").read_text(encoding="utf-8"), fixture, time, pressure)
                zfinal = zero_state((p0/"trial-final.txt").read_text(encoding="utf-8"),
                                    fixture, t0["end_s"], pressure)
                audit_zero(z, zfork, zfinal, low_data["source_storage_"+arm+"_storage_m3"], fixture, t0)
                if arm in compatible:
                    physical, displacement = cap_data[arm+"_physical"], cap_data[arm+"_solid_displacement"]
                    new_det = verify_geometry(chart, a, d, physical, displacement,
                        ale_data[arm+"_physical_before_velocity_repair"], ale_data[arm+"_solid_displacement"])
                    arrays[arm+"_physical"] = physical
                    arrays[arm+"_solid_displacement"] = displacement
                for mode in ("area", "flow"):
                    name1 = mode+"-"+scale+"-"+sign
                    p1 = r1/"source"/name1
                    if "source/"+name1 not in rep1["cases"]:
                        raise ValueError("missing qualified 1D fork")
                    ofork = one_state(wrap_adapter(policy, (p1/"fork.txt").read_text(encoding="utf-8")), config, time)
                    prefix = "source_"+mode+"_"+arm+"_"
                    audit_fork(o, ofork, low_data[prefix+"area_m2"], low_data[prefix+"flow_m3_s"],
                               config, _json(p1/"trial.json"))
                    key = mode+"_"+arm
                    storage, area = zfork["volume_m3"][2:], ofork["area_m2"]
                    frozen = audit_inventory(base, domain_inventory(storage, area, o["dx_m"], det))
                    row = {"time_s":time, "native_0d_fork_sha256":digest(p0/"fork.txt"),
                           "native_1d_fork_sha256":digest(p1/"fork.txt"),
                           "frozen_3d_candidate":frozen,
                           "native_coupled_restart_qualified":False}
                    arrays[key+"_storage_m3"] = storage
                    arrays[key+"_area_m2"] = area
                    arrays[key+"_flow_m3_s"] = ofork["flow_m3_s"]
                    if arm in compatible:
                        row["perturbed_3d_candidate"] = {"state":"DETACHED_INVENTORY_CANDIDATE",
                            **audit_inventory(base, domain_inventory(storage, area, o["dx_m"], new_det))}
                    else:
                        row["perturbed_3d_candidate"] = dict(cap_rep["cases"][arm])
                    results[key] = row
    if [_inventory(p) for p in inputs] != before:
        raise ValueError("retained joint input changed")
    report = {"schema":SCHEMA, "version":1, "accepted_time_s":time,
              "accepted_source_generation_files":evidence["generation_files"],
              "low_chart_manifest_sha256":anchor, "ale_projection_manifest_sha256":ale_anchor,
              "native_0d_report_sha256":digest(r0/"report.json"),
              "native_1d_report_sha256":digest(r1/"report.json"),
              "cap_report_sha256":digest(rc/"report.json"),
              "cases":results, "frozen_3d_candidates":len(results),
              "perturbed_3d_candidates":2*len(compatible),
              "source_unchanged":True, "native_checkpoint_modified":False,
              "native_coupled_restart_qualified":False,
              "scope":"source-stage composition of separately qualified forks; no coupled pressure or history repair"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".joint-restart-", dir=dest.parent) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        np.savez_compressed(stage/"operands.npz", **arrays)
        dump_json(stage/"report.json", report)
        dump_json(stage/"manifest.json", {"schema":SCHEMA, "version":1, "files":_inventory(stage)})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return {**report, "manifest_sha256":digest(dest/"manifest.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("low", "ale", "native0", "native1", "cap", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.low, args.ale, args.native0, args.native1, args.cap,
                         args.destination), indent=2, allow_nan=False))
