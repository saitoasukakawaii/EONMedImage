"""Read-only original-grid paired TL/FL diagnostics and immutable local report.

No model inference, mask repair, downstream execution or clinical approval.
The existing independent evidence checker remains the accuracy gate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from skimage.morphology import skeletonize

from ..exchange.bundle import digest
from ..io.volume import read_volume
from ..validation import _union_bounds
from .contracts import ModelSpec, aligned, fingerprint
from .dataset import load_manifest
from .evidence import check_evidence


def _json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular local JSON file required")
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _arm(manifest_sha, root, config):
    root, config = Path(root), Path(config)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("regular cohort directory required")
    doc = _json(config)
    if set(doc) - {"model", "config"} or not isinstance(doc.get("config", {}), dict):
        raise ValueError("invalid inference configuration")
    spec = ModelSpec(**doc["model"])
    contract = _json(root/"contract.json")
    if (contract.get("schema") != "eonmedimage.ai.cohort.v1"
            or contract.get("dataset_sha256") != manifest_sha
            or contract.get("model_config_sha256") != digest(config)):
        raise ValueError("cohort does not bind supplied dataset and model")
    if (not isinstance(contract.get("min_dice"), (int, float))
            or isinstance(contract["min_dice"], bool)
            or not 0 <= contract["min_dice"] <= 1):
        raise ValueError("invalid frozen Dice gate")
    for key in ("min_cases", "min_reference_cases"):
        if type(contract.get(key)) is not int or contract[key] < 1:
            raise ValueError("invalid frozen coverage gate")
    return root, spec, doc.get("config", {}), contract


def _pack(arm, case, src, ref):
    root, spec, config, contract = arm
    pack = root/case.id
    identity = digest(pack/"manifest.json")
    report = check_evidence(pack)
    run = _json(pack/"run.json")
    if (run.get("model") != spec.to_dict()
            or _json(pack/"configuration.json") != config
            or run.get("device_requested") != contract["device_requested"]
            or run.get("parent_evidence_sha256") is not None
            or (pack/"review.json").exists()
            or report["policy"] != {"min_dice": contract["min_dice"], "max_components": {}}
            or report["input_sha256"] != fingerprint(src)
            or report["ground_truth_sha256"] != fingerprint(ref)):
        raise ValueError("case evidence differs from frozen prediction contract")
    pred = aligned(src, read_volume(pack/"prediction.npz", "label"))
    if (fingerprint(pred) != report["prediction_sha256"]
            or digest(pack/"manifest.json") != identity
            or not set(map(int, np.unique(pred.data))) <= {0, *spec.labels}):
        raise ValueError("prediction identity or label vocabulary differs")
    return pred, report, identity


def _centerline(a, b, budget):
    # Lee thinning is a voxel-grid topology proxy, not an anatomical
    # centerline or a physical branch-length estimator.
    if not a.any() or not b.any():
        return {"status": "EMPTY_MASK", "cldice": None}
    box = _union_bounds(a, b)
    shape = tuple(x.stop-x.start+2 for x in box)
    if int(np.prod(shape, dtype=object)) > budget:
        return {"status": "BUDGET_EXCEEDED", "cldice": None}
    x = np.pad(a[box], 1)
    y = np.pad(b[box], 1)
    sx = skeletonize(x, method="lee").astype(bool)
    sy = skeletonize(y, method="lee").astype(bool)
    nx, ny = int(sx.sum()), int(sy.sum())
    if not nx or not ny:
        return {"status": "EMPTY_SKELETON", "cldice": None,
                "predicted_skeleton_voxels": nx, "reference_skeleton_voxels": ny}
    precision = float(np.count_nonzero(sx & y)/nx)
    sensitivity = float(np.count_nonzero(sy & x)/ny)
    return {"status": "SCORED", "predicted_skeleton_voxels": nx,
            "reference_skeleton_voxels": ny, "topology_precision": precision,
            "topology_sensitivity": sensitivity,
            "cldice": 2*precision*sensitivity/(precision+sensitivity)
            if precision+sensitivity else 0.0}


def _metrics(pred, ref, report, labels, budget):
    ids = (0, *labels)
    matrix = [[int(np.count_nonzero((ref.data == r) & (pred.data == p)))
               for p in ids] for r in ids]
    voxel = float(np.prod(ref.spatial.spacing))
    result = {}
    for k in labels:
        a, b = pred.data == k, ref.data == k
        na, nb = int(a.sum()), int(b.sum())
        m = report["metrics"][str(k)]
        result[str(k)] = {
            "dice": m["dice"], "hd95_mm": m["hd95_mm"], "assd_mm": m["assd_mm"],
            "predicted_volume_mm3": na*voxel, "reference_volume_mm3": nb*voxel,
            "volume_delta_mm3": (na-nb)*voxel,
            "absolute_volume_error_mm3": abs(na-nb)*voxel,
            "predicted_components": m["components"],
            "centerline": _centerline(a, b, budget)}
    return {"labels_in_matrix_order": list(ids),
            "confusion_reference_rows_prediction_columns": matrix, "labels": result}


def _disagreement(a, b, ref):
    d = a.data != b.data
    aw, bw = a.data != ref.data, b.data != ref.data
    count = int(d.sum())
    bbox = None
    if count:
        slices = _union_bounds(d, d)
        # Voxel-center corners in physical LPS; valid for rotated/reflected axes.
        corners = np.array([[x, y, z]
                            for x in (slices[0].start, slices[0].stop-1)
                            for y in (slices[1].start, slices[1].stop-1)
                            for z in (slices[2].start, slices[2].stop-1)])
        world = ref.spatial.world(corners)
        bbox = [world.min(axis=0).tolist(), world.max(axis=0).tolist()]
    return {"disagree_voxels": count,
            "disagree_volume_mm3": count*float(np.prod(ref.spatial.spacing)),
            "disagree_bbox_voxel_centers_lps_mm": bbox,
            "baseline_only_wrong_voxels": int(np.count_nonzero(aw & ~bw)),
            "variant_only_wrong_voxels": int(np.count_nonzero(bw & ~aw)),
            "both_wrong_voxels": int(np.count_nonzero(aw & bw)),
            "agree_but_wrong_voxels": int(np.count_nonzero(~d & aw)),
            "scope": "two-model disagreement; not calibrated uncertainty"}


def _summary(rows, labels):
    result = {}
    for k in map(str, labels):
        result[k] = {}
        for metric in ("dice", "hd95_mm", "assd_mm", "absolute_volume_error_mm3", "cldice"):
            groups = {}
            available = 0
            for row in rows:
                if "baseline" not in row:
                    groups.setdefault(row["group"], []).append(None)
                    continue
                def val(arm):
                    m = row[arm]["labels"][k]
                    return m["centerline"]["cldice"] if metric == "cldice" else m[metric]
                a, b = val("baseline"), val("variant")
                pair = None if a is None or b is None else (a, b)
                groups.setdefault(row["group"], []).append(pair)
                available += pair is not None
            complete = [np.mean(v, axis=0) for v in groups.values()
                        if all(x is not None for x in v)]
            # No complete-case-only mean masquerading as a full comparison.
            all_complete = len(complete) == len(groups) and bool(groups)
            value = np.mean(complete, axis=0) if all_complete else None
            result[k][metric] = {
                "paired_cases_available": available, "expected_cases": len(rows),
                "complete_groups": len(complete), "expected_groups": len(groups),
                "baseline_group_mean": float(value[0]) if all_complete else None,
                "variant_group_mean": float(value[1]) if all_complete else None,
                "variant_minus_baseline": float(value[1]-value[0]) if all_complete else None,
                "status": "COMPLETE" if all_complete else "INCOMPLETE_OR_UNDEFINED"}
    return result


def audit_pair(manifest, baseline, baseline_config, variant, variant_config,
               *, max_skeleton_voxels):
    """Compare all prespecified test cases without running either backend."""
    if type(max_skeleton_voxels) is not int or max_skeleton_voxels < 1:
        raise ValueError("explicit positive skeleton voxel budget required")
    manifest_sha = digest(manifest)
    # Existing dataset loader checks group separation, exact assets and
    # numeric duplicate images, including development/test overlap.
    cases = [c for c in load_manifest(manifest) if c.split == "test"]
    a = _arm(manifest_sha, baseline, baseline_config)
    b = _arm(manifest_sha, variant, variant_config)
    if a[0].resolve() == b[0].resolve():
        raise ValueError("distinct cohort directories required")
    labels = a[1].labels
    keys = ("dataset_sha256", "device_requested", "min_dice",
            "min_cases", "min_reference_cases")
    if (labels != b[1].labels or a[1].required != b[1].required
            or a[1].modality != b[1].modality
            or any(a[3][k] != b[3][k] for k in keys)
            or len(cases) < a[3]["min_cases"]):
        raise ValueError("incompatible frozen cohort policies or label vocabulary")
    rows = []
    coverage = {str(k): 0 for k in labels}
    for c in cases:
        row = {"case": c.id, "group": c.group}
        try:
            src, ref = c.load()
            if not set(map(int, np.unique(ref.data))) <= {0, *labels}:
                raise ValueError("reference vocabulary differs")
            for k in labels:
                coverage[str(k)] += bool(np.any(ref.data == k))
            pa, ra, ha = _pack(a, c, src, ref)
            pb, rb, hb = _pack(b, c, src, ref)
            left = _metrics(pa, ref, ra, labels, max_skeleton_voxels)
            right = _metrics(pb, ref, rb, labels, max_skeleton_voxels)
            row.update(baseline=left, variant=right,
                       baseline_evidence_sha256=ha, variant_evidence_sha256=hb,
                       baseline_gate_passed=ra["passed"], variant_gate_passed=rb["passed"],
                       disagreement=_disagreement(pa, pb, ref))
        except Exception as exc:
            row = {"case": c.id, "group": c.group, "error_type": type(exc).__name__}
        rows.append(row)
    if (digest(manifest) != manifest_sha or digest(baseline_config) != a[3]["model_config_sha256"]
            or digest(variant_config) != b[3]["model_config_sha256"]):
        raise ValueError("study inputs changed during audit")
    complete = all("baseline" in row for row in rows)
    summary = _summary(rows, labels)
    return {"schema": "eonmedimage.ai.native-pair-diagnostics.v1",
            "dataset_sha256": manifest_sha, "baseline_contract": a[3],
            "variant_contract": b[3], "baseline_model": a[1].to_dict(),
            "variant_model": b[1].to_dict(), "max_skeleton_voxels": max_skeleton_voxels,
            "expected_cases": len(cases), "reference_coverage": coverage,
            "evidence_complete": complete,
            "original_cohort_gates_passed": complete
            and all(n >= a[3]["min_reference_cases"] for n in coverage.values())
            and all(r["baseline_gate_passed"] and r["variant_gate_passed"] for r in rows),
            "paired_group_means": summary, "cases": rows,
            "scope": "local reference diagnostics; no model selection, calibrated uncertainty, downstream solver or clinical validation"}


def archive_pair(destination, result):
    """Never overwrite an audit, including one reporting failed science."""
    raw = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
           + "\n").encode("utf-8")
    with Path(destination).open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return _sha(raw)


def verify_archive(destination, expected_sha256, result):
    path = Path(destination)
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular local audit archive required")
    raw = path.read_bytes()
    if _sha(raw) != expected_sha256 or json.loads(raw) != result:
        raise ValueError("archived diagnostics differ from fresh evidence audit")
    return expected_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest")
    p.add_argument("baseline")
    p.add_argument("baseline_config")
    p.add_argument("variant")
    p.add_argument("variant_config")
    p.add_argument("archive")
    p.add_argument("--max-skeleton-voxels", type=int, required=True)
    p.add_argument("--verify-sha256")
    args = p.parse_args()
    result = audit_pair(args.manifest, args.baseline, args.baseline_config,
                        args.variant, args.variant_config,
                        max_skeleton_voxels=args.max_skeleton_voxels)
    sha = (verify_archive(args.archive, args.verify_sha256, result)
           if args.verify_sha256 is not None else archive_pair(args.archive, result))
    print(json.dumps({"archive_sha256": sha, "evidence_complete": result["evidence_complete"],
                      "original_cohort_gates_passed": result["original_cohort_gates_passed"]}))
    return 0 if result["original_cohort_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
