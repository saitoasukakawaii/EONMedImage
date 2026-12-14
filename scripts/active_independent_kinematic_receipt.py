"""Read-only independent replay of a pinned retained nonlinear package."""
import argparse
import json
from pathlib import Path

import numpy as np

from active_evidence_review import _inventory, _json
from active_state_chart_audit import source_chart
from eonmedimage.exchange.independent_kinematic_receipt import verify_candidate

SCHEMA = "eonmedimage.retained-nonlinear-joint-projection"
ARMS = {"full_plus":1e-5,"full_minus":-1e-5,
        "half_plus":5e-6,"half_minus":-5e-6}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_cases(chart, a, d, report, arrays):
    cases = report["cases"]
    require(set(cases) == set(ARMS), "unexpected nonlinear arm set")
    keys = set(arrays)
    predictor = {"wall_tangent","velocity_derivative_s_inv"}
    has_predictor = predictor <= keys
    require(has_predictor or not predictor & keys, "incomplete predictor operands")
    expected = set(predictor) if has_predictor else set()
    results = {}
    for arm, amplitude in ARMS.items():
        case = cases[arm]
        qualified = case["finite_candidate_qualified"]
        require(type(qualified) is bool, "invalid candidate qualification flag")
        if not qualified:
            state = ("REJECTED_NONLINEAR_CANDIDATE" if has_predictor else
                     "NO_QUALIFIED_LINEAR_PREDICTOR")
            require(case["state"] == state and isinstance(case.get("reason"),str)
                    and case["reason"], "unexplained negative nonlinear arm")
            results[arm] = {"state": "RETAINED_NEGATIVE_NOT_REPROVED",
                            "reason": case["reason"]}
            continue
        require(has_predictor and case["state"] == "DETACHED_NONLINEAR_KINEMATIC_CANDIDATE"
                and case["amplitude_m"] == amplitude
                and case.get("native_dae_qualified") is False
                and case.get("native_checkpoint_modified") is False,
                "invalid positive nonlinear arm")
        fields = [arm+suffix for suffix in
                  ("_physical","_solid_displacement","_geometry_increment")]
        expected.update(fields)
        require(set(fields)<=keys, "missing accepted candidate operands")
        results[arm] = {"state":"INDEPENDENT_FINITE_KINEMATIC_GATES_PASSED",
                        **verify_candidate(chart,a,d,*(arrays[k] for k in fields),
                                           arrays["wall_tangent"],
                                           arrays["velocity_derivative_s_inv"],amplitude)}
    require(keys == expected, "extra or rejected candidate operands")
    accepted = sum(v["state"]=="INDEPENDENT_FINITE_KINEMATIC_GATES_PASSED"
                   for v in results.values())
    require(type(report["finite_compatible_arms"]) is int
            and report["finite_compatible_arms"] == accepted,
            "nonlinear accepted arm count mismatch")
    return results, accepted


def verify(retained, nonlinear):
    retained, nonlinear = Path(retained), Path(nonlinear)
    rb, nb = _inventory(retained), _inventory(nonlinear)
    package = nonlinear/"nonlinear-joint"
    require(not package.is_symlink() and {p.name for p in package.iterdir()} ==
            {"manifest.json","report.json","operands.npz"}, "invalid nonlinear package")
    manifest = _json(package/"manifest.json")
    inventory = _inventory(package)
    require(manifest == {"schema":SCHEMA,"version":1,"files":
                         {k:v for k,v in inventory.items() if k!="manifest.json"}},
            "nonlinear package manifest mismatch")
    report = _json(package/"report.json")
    receipt = _json(nonlinear/"nonlinear-joint-receipt.json")
    require(receipt == {**report,"manifest_sha256":inventory["manifest.json"]},
            "nonlinear receipt binding mismatch")
    anchor = _json(retained/"projection-preparation.json")["projection_manifest_sha256"]
    require(anchor == rb["projection/manifest.json"] == report["projection_manifest_sha256"],
            "projection manifest binding mismatch")
    chart,_,a,d,evidence = source_chart(retained/"prior")
    require(report["schema"] == SCHEMA and report["version"] == 1
            and report["source_generation_files"] == evidence["generation_files"]
            and report["native_dae_qualified"] is False
            and report["native_checkpoint_modified"] is False
            and report["source_unchanged"] is True, "nonlinear source identity mismatch")
    with np.load(package/"operands.npz",allow_pickle=False) as arrays:
        require(len(arrays.files) == len(set(arrays.files)), "duplicate operand key")
        results, accepted = verify_cases(chart,a,d,report,arrays)
    require(_inventory(retained)==rb and _inventory(nonlinear)==nb,
            "retained evidence mutated")
    return {"schema":"eonmedimage.independent-nonlinear-kinematic-receipt","version":1,
            "nonlinear_manifest_sha256":inventory["manifest.json"],
            "projection_manifest_sha256":anchor,
            "source_generation_files":evidence["generation_files"],
            "cases":results,"verified_finite_arms":accepted,
            "physical_candidate_exists":accepted>0,
            "source_unchanged":True,"native_dae_qualified":False,
            "scope":"independent finite operand gates; negative arms retained, not reproved; no native solve"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("retained",type=Path)
    p.add_argument("nonlinear",type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.retained,args.nonlinear),indent=2,allow_nan=False))
