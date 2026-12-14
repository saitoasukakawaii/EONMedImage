"""Detached joint restart bookkeeping for the reviewed three-domain ring.

This module never edits native checkpoints or certifies coupled DAE equilibrium.
"""
import json
import math

import numpy as np


_SOURCE_KEYS = ("source_inputs", "accepted_generation", "generation_files",
                "segment_files", "dt_s", "ranks")


def bind_accepted_source(low, geometry, *, time_s):
    """Require the very same accepted native generation, not just a clock."""
    for key in _SOURCE_KEYS:
        if key not in low or key not in geometry or low[key] != geometry[key]:
            raise ValueError("joint accepted source mismatch: " + key)
    if (not math.isfinite(time_s) or time_s <= 0 or time_s != low["dt_s"]
            or low["ranks"] != 1):
        raise ValueError("joint accepted source clock/rank mismatch")
    if not low["generation_files"] or not low["source_inputs"]:
        raise ValueError("joint accepted source lacks evidence identity")


def _positive_vector(value, label):
    a = np.asarray(value, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("invalid positive volume operands: " + label)
    return a


def domain_inventory(storage_m3, area_m2, dx_m, fluid_tet_det_m3):
    """Independently sum physical storage, FV cells, and fluid Tet4 volumes."""
    storage = _positive_vector(storage_m3, "0D")
    area = _positive_vector(area_m2, "1D")
    if len(storage) != 3 or len(area) < 2 or not math.isfinite(dx_m) or dx_m <= 0:
        raise ValueError("invalid reviewed storage/grid dimensions")
    det = np.asarray(fluid_tet_det_m3, dtype=float)
    if det.ndim != 1 or not len(det) or not np.isfinite(det).all() or np.any(det == 0):
        raise ValueError("invalid fluid tetrahedron determinant")
    # Inversion relative to reference orientation is checked by StateChart.
    out = {"0D": math.fsum(storage.tolist()),
           "1D": math.fsum(float(x)*dx_m for x in area),
           "3D": math.fsum((abs(det)/6).tolist())}
    if not all(math.isfinite(x) and x > 0 for x in out.values()):
        raise ValueError("invalid integrated inventory")
    return out


def audit_inventory(accepted, candidate):
    """Separate conservation is mandatory even when global errors cancel."""
    if set(accepted) != {"0D", "1D", "3D"} or set(candidate) != set(accepted):
        raise ValueError("incomplete joint inventory")
    relative = {"0D": 64*np.finfo(float).eps,
                "1D": 64*np.finfo(float).eps, "3D": 5e-13}
    domains = {}
    for domain in ("0D", "1D", "3D"):
        a, b = float(accepted[domain]), float(candidate[domain])
        if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
            raise ValueError("invalid joint volume: " + domain)
        defect, budget = b-a, float(relative[domain]*a)
        if abs(defect) > budget:
            raise ValueError("separate domain inventory changed: " + domain)
        domains[domain] = {"accepted_m3": a, "candidate_m3": b,
                           "defect_m3": defect, "budget_m3": budget}
    defect = math.fsum(d["defect_m3"] for d in domains.values())
    budget = math.fsum(d["budget_m3"] for d in domains.values())
    if abs(defect) > budget:
        raise ValueError("combined inventory changed")
    return {"domains": domains,
            "accepted_total_m3": math.fsum(float(x) for x in accepted.values()),
            "candidate_total_m3": math.fsum(float(x) for x in candidate.values()),
            "total_defect_m3": defect, "total_budget_m3": budget,
            "separate_and_combined_inventory_preserved": True}


def verify_cap_candidates(report, operand_names):
    """Bind positive/negative cap arm records to exact available operands."""
    cases = report["cases"]
    expected = {s+"_"+a for s in ("full", "half") for a in ("plus", "minus")}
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
    if set(operand_names) != arrays or report["compatible_arms"] != len(accepted):
        raise ValueError("retained cap arms/operands mismatch")
    return accepted


def verify_legacy_native_1d_receipt(report, receipt_text):
    """Verify the exact terminal JSON emitted by the pinned native 1D audit.

    Its historical tee output includes native initialization diagnostics on
    stdout. The report itself is read from the strict standalone JSON file.
    Do not search for an arbitrary matching object inside a log or discard
    malformed trailing data: only the complete final serialized report on
    a fresh line is accepted.
    """
    expected = json.dumps(report, indent=2, allow_nan=False)
    actual = receipt_text.rstrip("\n")
    if actual != expected and not actual.endswith("\n"+expected):
        raise ValueError("native 1D terminal receipt differs from report")
