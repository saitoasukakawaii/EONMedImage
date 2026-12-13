"""Review-linked geometry, verified native mesh and existing FSI sensitivity audit.

No automatic review, mesh generation, native solve or clinical qualification.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from ..exchange.bundle import digest
from ..exchange.run_prepared import verify_prepared
from .anatomy import _load_reviewed, dissection_candidate
from .evidence import check_evidence
from .fsi_sensitivity import compare_fsi_variants
from .native_pair import archive_pair, verify_archive
from .qualification import check_review_chain
from .solver_qualification import check_handoff

GATES = {"max_mass_m3_s", "max_inlet_error_m3_s", "max_residual"}


def _tet_stats(points, cells):
    """Independent Tet4 metrics from the serialized SI coordinates."""
    p, t = np.asarray(points, float), np.asarray(cells)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or t.ndim != 2 or t.shape[1] != 4 or t.dtype.kind not in "iu"
            or not len(t) or t.min() < 0 or t.max() >= len(p)):
        raise ValueError("finite nonempty SI Tet4 mesh required")
    volume, min_ratio, negative, min_volume, max_volume = 0., float("inf"), 0, float("inf"), 0.
    for start in range(0, len(t), 32768):
        x = p[t[start:start+32768]]
        edge = x[:, 1:] - x[:, :1]
        signed = np.einsum("ij,ij->i", edge[:, 0],
                           np.cross(edge[:, 1], edge[:, 2])) / 6.
        v = np.abs(signed)
        l2 = sum(np.sum((x[:, i]-x[:, j])**2, axis=1)
                 for i in range(4) for j in range(i+1, 4))
        if np.any(v <= 0) or np.any(l2 <= 0) or not np.isfinite(v).all() or not np.isfinite(l2).all():
            raise ValueError("degenerate or nonfinite tetrahedron")
        ratio = 12. * (3. * v)**(2./3.) / l2
        if not np.isfinite(ratio).all():
            raise ValueError("nonfinite tetrahedron quality")
        volume += float(v.sum())
        negative += int(np.count_nonzero(signed < 0))
        min_ratio = min(min_ratio, float(ratio.min()))
        min_volume = min(min_volume, float(v.min()))
        max_volume = max(max_volume, float(v.max()))
    if not np.isfinite(volume):
        raise ValueError("nonfinite total volume")
    return {"tetrahedra": len(t), "used_nodes": int(len(np.unique(t))),
            "absolute_volume_m3": volume, "minimum_cell_volume_m3": min_volume,
            "maximum_cell_volume_m3": max_volume, "minimum_mean_ratio": min_ratio,
            "negative_orientation_cells": negative}


def _mesh_stats(path):
    import meshio
    with contextlib.redirect_stdout(io.StringIO()):
        mesh = meshio.read(path)
    return _tet_stats(mesh.points, mesh.get_cells_type("tetra"))


def _read_arm(entry):
    if not isinstance(entry, dict) or set(entry)-{"original", "reviewed", "handoff", "execution"} or not {"original", "reviewed", "handoff"} <= set(entry):
        raise ValueError("explicit original, reviewed and handoff paths required")
    original, reviewed, handoff = (Path(entry[k]) for k in ("original", "reviewed", "handoff"))
    raw = check_evidence(original)
    previous = json.loads((original/"run.json").read_text())
    if previous.get("parent_evidence_sha256") is not None or (original/"review.json").exists():
        raise ValueError("original must be uncorrected evidence")
    edits = check_review_chain(original, reviewed)
    src, pred, spec, receipt, gt, reviewed_sha = _load_reviewed(reviewed)
    h = check_handoff(reviewed, handoff)
    if h["scope"] != "PREPARED_NOT_SOLVED":
        raise ValueError("prepared native FSI handoff required")
    anatomy = dissection_candidate(src, pred, spec, receipt, h["mapping"],
                                   ground_truth=gt,
                                   allow_disconnected_false_lumen=h.get("allow_disconnected_false_lumen", False))
    case = handoff/"case"
    cfg = verify_prepared(case)
    q = json.loads((case/"qualification.json").read_text())
    stats = {k: _mesh_stats(case/"mesh"/(k+".msh")) for k in ("fluid", "solid")}
    return {"source_sha256": raw["input_sha256"], "ground_truth_sha256": raw["ground_truth_sha256"],
            "label_semantics": {"labels": list(spec.labels), "required": list(spec.required),
                                "modality": spec.modality},
            "mapping": h["mapping"],
            "allow_disconnected_false_lumen": h.get("allow_disconnected_false_lumen", False),
            "input_spec": q["input_spec"], "configuration": cfg,
            "original_evidence_sha256": digest(original/"manifest.json"),
            "reviewed_evidence_sha256": reviewed_sha,
            "reviewed_prediction_sha256": h["prediction_sha256"],
            "original_gate_passed": raw["passed"], "review_edits": edits,
            "anatomy": anatomy.report(), "mesh_quality": q["mesh_quality"],
            "native_mesh": stats, "mesh_manifest_sha256": digest(case/"mesh/manifest.json"),
            "handoff_sha256": digest(handoff/"ai_handoff.json")}


def _deltas(a, b):
    if set(a) != set(b):
        raise ValueError("incompatible numeric metric keys")
    return {k: b[k]-a[k] for k in a}


def audit_downstream(baseline, variant, *, gates):
    """Audit a matched reviewed pair without running a solver.

    Match the complete preparation policy and native solver configuration.
    Mesh quality is independently verified by EONMesh; additional Tet4
    diagnostics are reconstructed from the actual serialized native mesh.
    """
    if (not isinstance(gates, dict) or set(gates) != GATES
            or any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0
                   for v in gates.values())):
        raise ValueError("explicit positive numerical gates required")
    a, b = _read_arm(baseline), _read_arm(variant)
    for key in ("source_sha256", "ground_truth_sha256", "label_semantics", "mapping",
                "allow_disconnected_false_lumen", "input_spec", "configuration"):
        if a[key] != b[key]:
            raise ValueError("paired reviewed source/semantics/preparation/physics differ: "+key)
    if a["reviewed_prediction_sha256"] == b["reviewed_prediction_sha256"]:
        raise ValueError("reviewed geometry must differ")
    av, bv = a["anatomy"]["volumes_mm3"], b["anatomy"]["volumes_mm3"]
    tears_a = {t["name"]: {k: v for k, v in t.items() if k != "name"}
               for t in a["anatomy"]["tears"]}
    tears_b = {t["name"]: {k: v for k, v in t.items() if k != "name"}
               for t in b["anatomy"]["tears"]}
    if set(tears_a) != set(tears_b):
        raise ValueError("paired tear identities differ")
    changes = {"anatomy_volume_delta_mm3": _deltas(av, bv),
               "tear_voxel_face_contact_delta_mm2": {k: _deltas(tears_a[k], tears_b[k])
                                                    for k in tears_a},
               "native_mesh_delta": {k: _deltas(a["native_mesh"][k], b["native_mesh"][k])
                                     for k in ("fluid", "solid")}}
    has_a, has_b = bool(baseline.get("execution")), bool(variant.get("execution"))
    numerical = None
    if has_a and has_b:
        def f(entry):
            return {"evidence": entry["reviewed"], "handoff": entry["handoff"],
                    "execution": entry["execution"]}
        try:
            numerical = compare_fsi_variants(f(baseline), {"variant": f(variant)}, **gates)
            state = "PAIRED_NUMERICAL_HISTORY_CHECKED"
        except Exception as exc:
            state = "PAIRED_NUMERICAL_AUDIT_FAILED"
            numerical = {"error_type": type(exc).__name__}
    elif has_a or has_b:
        state = "INCOMPLETE_EXECUTION_PAIR"
    else:
        state = "GEOMETRY_AND_MESH_CHECKED_NOT_SOLVED"
    return {"schema": "eonmedimage.ai.reviewed-downstream-audit.v1",
            "state": state, "baseline": a, "variant": b, "changes": changes,
            "numerical_gates": gates, "numerical_sensitivity": numerical,
            "scope": "reviewed research sensitivity; segmentation, manual edits and discretization effects are confounded; not mesh convergence, patient physiology or clinical validation"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", help="local JSON with baseline, variant and gates")
    p.add_argument("archive")
    p.add_argument("--verify-sha256")
    args = p.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if set(spec) != {"baseline", "variant", "gates"}:
        raise ValueError("explicit paired local inputs and gates required")
    result = audit_downstream(**spec)
    sha = (verify_archive(args.archive, args.verify_sha256, result)
           if args.verify_sha256 is not None else archive_pair(args.archive, result))
    print(json.dumps({"archive_sha256": sha, "state": result["state"]}))
    return 0 if result["state"] == "PAIRED_NUMERICAL_HISTORY_CHECKED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
