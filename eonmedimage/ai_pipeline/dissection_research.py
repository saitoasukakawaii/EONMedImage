"""Dissection annotation coverage and unreviewed candidate geometry diagnostics.

Missing annotation is never treated as a confirmed negative. The local
candidate audit does not infer wall or thrombus from CTA, approve a
proposal, generate solver inputs, or initiate training.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..exchange.bundle import digest
from ..io.volume import read_volume
from ..preprocessing import crop
from ..reconstruction import mask_to_surface
from ..validation import _union_bounds
from .contracts import fingerprint, numeric_image_fingerprint
from .dataset import load_manifest
from .native_pair import archive_pair, verify_archive
from .vascular_proposals import thin_flap_candidates, tear_proposals

CLASSES = ("true_lumen", "false_lumen", "flap", "tear", "wall", "thrombus")
SPLITS = ("train", "validation", "test")
STATES = ("present", "absent", "unknown", "partial")


def _json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular local JSON file required")
    return json.loads(path.read_text(encoding="utf-8"))


def audit_coverage(manifest, declaration):
    """Bind explicit per-class completeness declarations to the actual case bytes."""
    manifest_sha, declaration_sha = digest(manifest), digest(declaration)
    doc = _json(declaration)
    if (not isinstance(doc, dict)
            or set(doc) != {"schema", "class_ids", "cases", "min_positive_groups"}
            or doc["schema"] != "eonmedimage.ai.dissection-coverage.v1"):
        raise ValueError("explicit dissection annotation declaration required")
    ids, limits = doc["class_ids"], doc["min_positive_groups"]
    if (not isinstance(ids, dict) or set(ids) != set(CLASSES)
            or any(type(v) is not int or not 0 < v <= 2**32-1 for v in ids.values())
            or len(set(ids.values())) != len(CLASSES)):
        raise ValueError("explicit distinct dissection class IDs required")
    if (not isinstance(limits, dict) or set(limits) != set(SPLITS)
            or any(not isinstance(row, dict) or set(row) != set(CLASSES)
                   or any(type(v) is not int or v < 0 for v in row.values())
                   for row in limits.values())):
        raise ValueError("explicit nonnegative positive-group coverage targets required")
    cases = load_manifest(manifest, verify=False)
    declared = doc["cases"]
    if not isinstance(declared, dict) or set(declared) != {c.id for c in cases}:
        raise ValueError("declaration must cover the exact case set")
    group_states = {s: {k: {} for k in CLASSES} for s in SPLITS}
    rows, seen = [], set()
    for c in cases:
        d = declared[c.id]
        if (not isinstance(d, dict)
                or set(d) != {"reviewed", "image_sha256", "reference_sha256", "states"}
                or d["reviewed"] is not True or d["image_sha256"] != c.image_sha256
                or d["reference_sha256"] != c.reference_sha256
                or not isinstance(d["states"], dict) or set(d["states"]) != set(CLASSES)
                or any(v not in STATES for v in d["states"].values())):
            raise ValueError("case declaration is incomplete or identity differs")
        image, ref = c.load()
        key = numeric_image_fingerprint(image)
        if key in seen:
            raise ValueError("duplicate image content in dataset")
        seen.add(key)
        actual_ids, counts = np.unique(ref.data, return_counts=True)
        observed = {int(k): int(n) for k, n in zip(actual_ids, counts)}
        if not set(observed) <= {0, *ids.values()}:
            raise ValueError("reference contains an undeclared class")
        row = {"case": c.id, "group": c.group, "split": c.split, "classes": {}}
        for k in CLASSES:
            state = d["states"][k]
            n = observed.get(ids[k], 0)
            if bool(n) != (state in ("present", "partial")):
                raise ValueError("declared class state conflicts with label voxels: "+k)
            row["classes"][k] = {"state": state, "voxels": n}
            group_states[c.split][k].setdefault(c.group, []).append(state)
        rows.append(row)
    coverage, blockers = {}, []
    for split in SPLITS:
        coverage[split] = {}
        for k in CLASSES:
            groups = group_states[split][k]
            unknown = sum(any(s in ("unknown", "partial") for s in states)
                          for states in groups.values())
            positive = sum("present" in states and all(s in ("present", "absent") for s in states)
                           for states in groups.values())
            negative = sum(all(s == "absent" for s in states) for states in groups.values())
            coverage[split][k] = {"groups": len(groups), "fully_declared_positive_groups": positive,
                                  "fully_declared_negative_groups": negative,
                                  "incomplete_groups": unknown,
                                  "required_positive_groups": limits[split][k]}
            if not groups or unknown or positive < limits[split][k]:
                blockers.append({"split": split, "class": k, "empty_split": not bool(groups),
                                 "incomplete_groups": unknown,
                                 "positive_group_shortfall": max(0, limits[split][k]-positive)})
    if digest(manifest) != manifest_sha or digest(declaration) != declaration_sha:
        raise ValueError("annotation inputs changed during audit")
    return {"schema": "eonmedimage.ai.dissection-coverage-result.v1",
            "dataset_sha256": manifest_sha, "declaration_sha256": declaration_sha,
            "class_ids": ids, "coverage": coverage, "cases": rows, "blockers": blockers,
            "exhaustive_declarations_and_requested_coverage_met": not blockers,
            "scope": "operator declarations and observed coverage; not authenticated ground truth, training adequacy or clinical validation"}


def _geometry(mask, max_surface_voxels):
    n = int(np.count_nonzero(mask.data))
    out = {"mask_sha256": fingerprint(mask), "voxels": n,
           "voxel_volume_mm3": n*float(np.prod(mask.spatial.spacing)),
           "components_6": int(ndi.label(mask.data, ndi.generate_binary_structure(3, 1))[1]),
           "source_fov_face_touches": [[axis, i] for axis in range(3) for i in (0, -1)
                                       if np.take(mask.data, i, axis=axis).any()]}
    if not n:
        out["surface_status"] = "EMPTY_CANDIDATE_NOT_CONFIRMED_ABSENCE"
        return out
    bounds = _union_bounds(mask.data, mask.data)
    if math.prod(s.stop-s.start+2 for s in bounds) > max_surface_voxels:
        out["surface_status"] = "BUDGET_EXCEEDED"
        return out
    roi = crop(mask, [s.start for s in bounds], [s.stop for s in bounds])
    try:
        q = mask_to_surface(roi).quality()
        out["surface_status"] = "EDGE_MANIFOLD_CHECKED"
        out["surface_quality"] = q
        vol = q["signed_volume_mm3"]
        out["surface_minus_voxel_volume_mm3"] = None if vol is None else vol-out["voxel_volume_mm3"]
    except (ValueError, RuntimeError) as exc:
        out["surface_status"] = "RECONSTRUCTION_FAILED"
        out["error_type"] = type(exc).__name__
    return out


def audit_candidates(labels, envelope, *, tl_id, fl_id, max_gap_mm, balance_mm,
                     max_voxels, max_surface_voxels, external_masks):
    """Reuse existing physical gap/contact algorithms and audit proposal geometry.

    Wall/thrombus masks are supplied explicitly, not inferred. No mask is
    combined with existing labels or converted to an anatomical approval.
    """
    if (type(max_surface_voxels) is not int or max_surface_voxels < 1
            or not isinstance(external_masks, dict)
            or not set(external_masks) <= {"wall", "thrombus"}):
        raise ValueError("explicit surface budget and optional external wall/thrombus masks required")
    flap, gap = thin_flap_candidates(labels, envelope, tl_id=tl_id, fl_id=fl_id,
                                    max_gap_mm=max_gap_mm, balance_mm=balance_mm,
                                    max_voxels=max_voxels)
    contacts = tear_proposals(labels, envelope, tl_id=tl_id, fl_id=fl_id,
                              max_voxels=max_voxels)
    external = {}
    for k in ("wall", "thrombus"):
        if k not in external_masks:
            external[k] = {"status": "NOT_SUPPLIED_NOT_CONFIRMED_ABSENCE"}
            continue
        mask = external_masks[k]
        if mask.kind != "mask" or mask.shape != labels.shape or not mask.spatial.same(labels.spatial):
            raise ValueError("external candidate must share the original physical grid")
        present = mask.data.astype(bool)
        external[k] = {"status": "EXTERNAL_CANDIDATE_REVIEW_REQUIRED",
                       "overlap_existing_label_voxels": int(np.count_nonzero(present & (labels.data != 0))),
                       "outside_envelope_voxels": int(np.count_nonzero(present & ~envelope.data.astype(bool))),
                       "geometry": _geometry(mask, max_surface_voxels)}
    return {"schema": "eonmedimage.ai.dissection-candidate-audit.v1",
            "label_sha256": fingerprint(labels), "envelope_sha256": fingerprint(envelope),
            "policy": {"tl_id": tl_id, "fl_id": fl_id, "max_gap_mm": max_gap_mm,
                       "balance_mm": balance_mm, "max_voxels": max_voxels,
                       "max_surface_voxels": max_surface_voxels},
            "flap_gap": {"proposal": gap, "geometry": _geometry(flap, max_surface_voxels)},
            "tear_contact_candidates": contacts, "external_candidates": external,
            "scope": "UNREVIEWED_GEOMETRY_DIAGNOSTICS; gap/contact is not proven anatomy or a smooth tear orifice; no automatic approval"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("coverage")
    c.add_argument("dataset")
    c.add_argument("declaration")
    c.add_argument("archive")
    c.add_argument("--verify-sha256")
    c = sub.add_parser("candidates")
    c.add_argument("labels")
    c.add_argument("envelope")
    c.add_argument("policy")
    c.add_argument("archive")
    c.add_argument("--verify-sha256")
    args = p.parse_args(argv)
    if args.command == "coverage":
        result = audit_coverage(args.dataset, args.declaration)
        ok = result["exhaustive_declarations_and_requested_coverage_met"]
        status = "DECLARED_COVERAGE_MET" if ok else "DECLARED_COVERAGE_BLOCKED"
    else:
        policy_sha = digest(args.policy)
        doc = _json(args.policy)
        if set(doc) != {"tl_id", "fl_id", "max_gap_mm", "balance_mm",
                        "max_voxels", "max_surface_voxels", "external_masks"}:
            raise ValueError("explicit candidate audit policy required")
        if not isinstance(doc["external_masks"], dict):
            raise ValueError("explicit external candidate map required")
        doc["external_masks"] = {k: read_volume(v, "mask") for k, v in doc["external_masks"].items()}
        result = audit_candidates(read_volume(args.labels, "label"),
                                  read_volume(args.envelope, "mask"), **doc)
        if digest(args.policy) != policy_sha:
            raise ValueError("candidate policy changed during audit")
        result["policy_sha256"] = policy_sha
        ok, status = True, "UNREVIEWED_DIAGNOSTICS_RECORDED"
    sha = (verify_archive(args.archive, args.verify_sha256, result)
           if args.verify_sha256 is not None else archive_pair(args.archive, result))
    print(json.dumps({"archive_sha256": sha, "state": status}))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
