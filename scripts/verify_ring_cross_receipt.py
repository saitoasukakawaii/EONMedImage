"""Offline cross-receipt gate for the pinned MEDIMG-136E-04K fixture.

Consumes existing primary assembly and independent archive review only.
No production imports, native runs or qualification of later stages.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

OUTER = "31222c2eb2fd212308d8768322a38a407d2b81281f72fac9ef9be5bd72d48bbe"
GENERATION = "2d2e591cfda9054bad68acc2f6ed514d159fc6ca863db12e0b8741e18dc80516"
MANIFESTS = {
    "0D": "98bce7b2326a1f78a8f564fe827014939e2aa5473a5d780e1501aab53a7dcf68",
    "1D": "5516a0d0425f6fd8dbad08715520085ee0b654ba965b94f818e4daeaee682a3a",
    "3D": "654a7cbe3463ca1cd1775d5010c17589fec9d715db1ad4cb280bbbdf34fa0041",
}
ARCHIVES = {
    "prior": "444253c737940ae8040a0dcaa44a042bd98a071d460b55c1350411e134d04e8a",
    "0D": "434d6d1772beceb02928d445f81b7f49edb411b05c8f90a186d510316598b9b7",
    "1D": "236b0528b2345a405a7b529b2569599f75e930e815d229266ddc4de894500cdf",
    "3D": "e62f9a5e9ab5be491fd5ec379839f74452dcdbe5efca69945c1405061d04bd93",
}
PORTS = {"0D": [0, 2], "1D": [0, 1], "3D": [1, 2]}
PRIMARY = "eonmedimage.retained-native-ring-jacobian"
INDEPENDENT = "eonmedimage.independent-ring-archive-review"
H = .00625


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "duplicate JSON key: " + k)
        result[k] = v
    return result


def bad_constant(value):
    raise ValueError("nonfinite JSON constant: " + value)


def read(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "expected regular evidence file")
    require(path.stat().st_size <= 8 * 1024 * 1024, "oversized evidence receipt")
    raw = path.read_bytes()
    return json.loads(raw, object_pairs_hook=unique, parse_constant=bad_constant), sha(raw)


def array(x, shape, label):
    a = np.asarray(x)
    require(a.shape == shape and a.dtype.kind in "iuf", "wrong shape/type: " + label)
    a = a.astype(float)
    require(np.isfinite(a).all(), "nonfinite: " + label)
    return a


def compare(x, y, shape, atol, rtol, label):
    a, b = array(x, shape, label), array(y, shape, label)
    delta = abs(a - b)
    require(np.isfinite(delta).all() and np.all(delta <= atol + rtol * np.maximum(abs(a), abs(b))),
            "cross-receipt mismatch: " + label)
    return float(np.max(delta))


def identity(obj):
    return (obj["source_outer_sha256"], obj["source_generation_sha256"], obj["duration_s"])


def review(primary, independent):
    require(primary["schema"] == PRIMARY and primary["version"] == 1
            and primary["source_unchanged"] is True and primary["native_runs_performed"] == 0,
            "unqualified primary receipt")
    require(independent["schema"] == INDEPENDENT and independent["version"] == 1
            and independent["native_runs_performed"] == 0
            and independent["nonlinear_closure_qualified"] is False
            and independent["native_restart_qualified"] is False,
            "unqualified independent receipt")
    a = primary["assembly"]
    anchor = (OUTER, GENERATION, H)
    require(identity(a) == identity(independent) == anchor and a["start_s"] == H
            and a["end_s"] == 2 * H and a["native_coupled_restart_qualified"] is False
            and a["instantaneous_jacobian_qualified"] is False, "wrong source or scope")
    require(independent["archive_sha256"] == ARCHIVES
            and independent["producer_manifest_sha256"] == MANIFESTS, "wrong producer evidence")
    require(set(primary["records"]) == set(primary["baseline"]) == set(independent["domains"]) == set(PORTS),
            "incomplete domain coverage")
    p = array(a["held_pressure_pa"], (3,), "held pressures")
    rebuilt_j, rebuilt_r = np.zeros((3, 3)), np.zeros(3)
    local_errors = {}
    for d, ix in PORTS.items():
        record, base, other = primary["records"][d], primary["baseline"][d], independent["domains"][d]
        require(record["domain"] == base["domain"] == d and identity(record) == identity(base) == anchor
                and record["start_s"] == base["start_s"] == H
                and record["time_level"] == base["time_level"] == "finite_window_mean"
                and record["flow_orientation"] == base["flow_orientation"] == "inward_positive"
                and base["state"] == "ACCEPTED" and base["evidence_sha256"] == MANIFESTS[d]
                and record["screen"]["screen_passed"] is True and other["arms"] == 9,
                "unqualified domain: " + d)
        for row in (record, base):
            require(np.array_equal(array(row["held_pressure_pa"], (2,), d), p[ix]), "wrong command: " + d)
        j = array(record["screen"]["qualified_mean_flow_jacobian"], (2, 2), d)
        q = array(base["mean_inward_flow_m3_s"], (2,), d)
        compare(q, record["screen"]["base_mean_inward_flow_m3_s"], (2,), 0, 0, d + " baseline")
        local_errors[d] = compare(j, other["half_jacobian"], (2, 2), 1e-18, 1e-9, d + " derivative")
        rebuilt_j[np.ix_(ix, ix)] += j
        rebuilt_r[ix] += q
    require(sum(x["manifest_files"] for x in independent["domains"].values()) == 208,
            "wrong retained producer inventory count")
    J = array(a["mean_flow_jacobian_m3_s_pa"], (3, 3), "primary matrix")
    R = array(a["mean_flow_residual_m3_s"], (3,), "primary residual")
    compare(J, rebuilt_j, (3, 3), 0, 0, "primary scatter")
    compare(R, rebuilt_r, (3,), 0, 0, "primary residual scatter")
    compare(R, primary["baseline_residual"]["residual_m3_s"], (3,), 0, 0, "primary baseline residual")
    jerr = compare(J, independent["jacobian_m3_s_pa"], (3, 3), 1e-18, 1e-9, "global Jacobian")
    rerr = compare(R, independent["residual_m3_s"], (3,), 1e-20, 1e-9, "global residual")
    singular = np.linalg.svd(J, compute_uv=False)
    require(singular[-1] > singular[0] * 1e-12, "unresolved Jacobian")
    cond = float(singular[0] / singular[-1])
    compare(cond, a["condition_number"], (), 1e-12, 1e-9, "primary condition")
    compare(cond, independent["condition_number"], (), 1e-12, 1e-9, "independent condition")
    candidate = p + np.linalg.solve(J, -R)
    perr = compare(candidate, independent["first_linearized_candidate_pa"], (3,), 1e-12, 1e-9, "linearized candidate")
    return {"schema": "eonmedimage.ring-cross-receipt", "version": 1,
            "source_outer_sha256": OUTER, "source_generation_sha256": GENERATION,
            "duration_s": H, "cross_receipt_agreement": True, "domains_reviewed": 3,
            "retained_arms_reviewed": 27, "local_jacobian_max_difference": local_errors,
            "jacobian_max_difference_m3_s_pa": jerr, "residual_max_difference_m3_s": rerr,
            "candidate_max_difference_pa": perr, "condition_number": cond,
            "native_runs_performed": 0, "nonlinear_closure_qualified": False,
            "native_restart_qualified": False}


def run(primary_dir, independent_path):
    root = Path(primary_dir)
    require(root.is_dir() and not root.is_symlink(), "expected assembly directory")
    require({x.name for x in root.iterdir()} == {"manifest.json", "report.json"}, "unexpected assembly inventory")
    manifest, mh = read(root / "manifest.json")
    primary, ph = read(root / "report.json")
    require(manifest == {"schema": PRIMARY, "version": 1, "files": {"report.json": ph}},
            "primary report manifest mismatch")
    independent, ih = read(independent_path)
    return {**review(primary, independent), "primary_manifest_sha256": mh,
            "primary_report_sha256": ph, "independent_report_sha256": ih}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary_assembly", type=Path)
    parser.add_argument("independent_report", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.primary_assembly, args.independent_report), indent=2, allow_nan=False))
