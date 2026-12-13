"""Local point-prompted 3D research candidates, never autonomous review.

The three-channel TorchScript ABI is deliberately explicit and is not
an adapter for an arbitrary pretrained foundation checkpoint.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..exchange.bundle import digest
from ..io.volume import read_volume
from ..preprocessing import crop, resample_to
from .cascade import _grid
from .contracts import ModelSpec, aligned, fingerprint, resolve_device
from .evidence import check_evidence, write_evidence

FIELDS = {"model", "roi_start_xyz", "roi_stop_xyz", "positive_lps_mm",
          "negative_lps_mm", "inference_spacing_mm", "max_source_voxels",
          "max_roi_voxels", "backend_config"}


def catalog():
    """Capabilities only. No download, model selection or qualification."""
    return {"existing_unprompted_registry": ["monai", "nnunet",
                "nv-segment-ct", "nv-segment-ctmr", "totalsegmentator"],
            "point_prompt_engines": {
                "point-prototype": {"asset_sha256": digest(Path(__file__)),
                                    "kind": "same-image few-click intensity baseline"},
                "point-torchscript": {"kind": "user-provisioned compatible 3D model",
                                      "abi": "float32[1,3,X,Y,Z] -> logits[1,2,X,Y,Z]"}},
            "scope": "capability listing; no external model weights or runtime qualification"}


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _policy(plan):
    if not isinstance(plan, dict) or set(plan) != FIELDS:
        raise ValueError("explicit complete point-prompt plan required")
    spec = ModelSpec(**plan["model"])
    if len(spec.labels) != 1 or spec.backend not in ("point-prototype", "point-torchscript"):
        raise ValueError("binary point-prompt model with one explicit foreground label required")
    if any(type(plan[k]) is not int or plan[k] < 1
           for k in ("max_source_voxels", "max_roi_voxels")):
        raise ValueError("explicit positive voxel budgets required")
    for key in ("positive_lps_mm", "negative_lps_mm"):
        rows = plan[key]
        if (not isinstance(rows, list) or not 1 <= len(rows) <= 256
                or any(not isinstance(row, list) or len(row) != 3
                       or any(type(x) not in (int, float) or not math.isfinite(x)
                              for x in row) for row in rows)):
            raise ValueError("1 to 256 finite explicit LPS points per polarity required")
    spacing = plan["inference_spacing_mm"]
    if spacing is not None and (not isinstance(spacing, list) or len(spacing) != 3
                                or not all(_positive(x) for x in spacing)):
        raise ValueError("explicit positive xyz inference spacing required")
    cfg = plan["backend_config"]
    if not isinstance(cfg, dict):
        raise ValueError("explicit backend configuration required")
    if spec.backend == "point-prototype":
        if (set(cfg) != {"intensity_scale", "distance_cap_mm", "spatial_weight"}
                or not _positive(cfg["intensity_scale"]) or not _positive(cfg["distance_cap_mm"])
                or type(cfg["spatial_weight"]) not in (int, float)
                or not math.isfinite(cfg["spatial_weight"]) or cfg["spatial_weight"] < 0):
            raise ValueError("invalid explicit prototype policy")
    elif (set(cfg) != {"model_path", "mean", "std", "distance_cap_mm"}
          or not isinstance(cfg["model_path"], str) or not cfg["model_path"]
          or type(cfg["mean"]) not in (int, float) or not math.isfinite(cfg["mean"])
          or not _positive(cfg["std"]) or not _positive(cfg["distance_cap_mm"])):
        raise ValueError("invalid explicit TorchScript policy")
    return spec


def _points(image, positive, negative):
    """Nearest voxel centers, reject out-of-FOV and conflicting clicks."""
    sets = []
    for points in (positive, negative):
        index = image.spatial.index(np.asarray(points, float))
        if not np.isfinite(index).all() or np.any(index < -.5) or np.any(index >= np.asarray(image.shape)-.5):
            raise ValueError("prompt lies outside explicit voxel field")
        voxels = [tuple(int(x) for x in row) for row in np.floor(index+.5)]
        if len(set(voxels)) != len(voxels):
            raise ValueError("duplicate snapped point")
        sets.append(voxels)
    if set(sets[0]) & set(sets[1]):
        raise ValueError("opposite prompts collide on this grid")
    return sets


def _roi(image, plan):
    if image.kind != "intensity" or math.prod(image.shape) > plan["max_source_voxels"]:
        raise ValueError("source intensity volume exceeds configured budget")
    lo, hi = plan["roi_start_xyz"], plan["roi_stop_xyz"]
    if (not isinstance(lo, list) or not isinstance(hi, list)
            or len(lo) != 3 or len(hi) != 3
            or any(type(v) is not int for v in lo+hi)
            or any(a < 0 or b <= a or b > n for a, b, n in zip(lo, hi, image.shape))
            or math.prod(b-a for a, b in zip(lo, hi)) > plan["max_roi_voxels"]):
        raise ValueError("invalid or over-budget explicit ROI")
    native = crop(image, lo, hi)
    points = _points(native, plan["positive_lps_mm"], plan["negative_lps_mm"])
    return native, points


def _distances(image, points, cap):
    fields = []
    for voxels in points:
        seed = np.ones(image.shape, dtype=bool)
        seed[tuple(np.asarray(voxels).T)] = False
        d = ndi.distance_transform_edt(seed, sampling=image.spatial.spacing)
        fields.append((np.minimum(d, cap)/cap).astype(np.float32))
    return fields


def _prototype(image, points, fields, config):
    """Few-click baseline: median intensities + normalized physical distance.

    This fits only point intensities from this target scan; it is not
    cross-patient few-shot transfer learning or a calibrated probability.
    """
    x = image.data.astype(np.float64)
    medians = [float(np.median(x[tuple(np.asarray(v).T)])) for v in points]
    distances = [np.abs(x-m)/config["intensity_scale"]
                 + config["spatial_weight"]*d for m, d in zip(medians, fields)]
    if not all(np.isfinite(d).all() for d in distances):
        raise ValueError("nonfinite prototype score")
    # Ties abstain to background; no claim that the background is annotated.
    return distances[0] < distances[1]


def _torchscript(image, fields, spec, config, device):
    import torch
    path = Path(config["model_path"])
    if path.is_symlink() or not path.is_file() or digest(path) != spec.asset_sha256:
        raise ValueError("trusted local TorchScript identity differs")
    model = torch.jit.load(str(path), map_location=device).eval()
    intensity = ((image.data.astype(np.float64)-config["mean"])/config["std"]).astype(np.float32)
    x = np.stack([intensity, *fields])[None]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite normalized model input")
    with torch.inference_mode():
        y = model(torch.from_numpy(x).to(device))
        if (not isinstance(y, torch.Tensor) or tuple(y.shape) != (1, 2, *image.shape)
                or not y.is_floating_point() or not torch.isfinite(y).all()):
            raise ValueError("invalid explicit two-channel model logits")
        result = y.argmax(1)[0].cpu().numpy() == 1
    if digest(path) != spec.asset_sha256:
        raise ValueError("model changed during inference")
    return result


def _diagnostics(image, pred, plan, spec):
    native, points = _roi(image, plan)
    pred = aligned(image, pred)
    lo, hi = plan["roi_start_xyz"], plan["roi_stop_xyz"]
    region = tuple(slice(a, b) for a, b in zip(lo, hi))
    roi = pred.data[region] == spec.labels[0]
    if int(roi.sum()) != int(np.count_nonzero(pred.data)):
        raise ValueError("candidate contains unknown or out-of-ROI labels")
    p, n = (roi[tuple(np.asarray(v).T)] for v in points)
    touched = []
    for axis in range(3):
        for i, artificial in ((0, lo[axis] > 0), (-1, hi[axis] < image.shape[axis])):
            if artificial and np.take(roi, i, axis=axis).any():
                touched.append([axis, i])
    return {"schema": "eonmedimage.ai.point-diagnostics.v1",
            "source_sha256": fingerprint(image), "prediction_sha256": fingerprint(pred),
            "roi_shape_xyz": list(native.shape),
            "positive_hits": int(p.sum()), "positive_total": len(p),
            "negative_hits": int((~n).sum()), "negative_total": len(n),
            "all_prompts_satisfied": bool(p.all() and (~n).all()),
            "artificial_boundary_touches": touched,
            "candidate_components": int(ndi.label(roi, ndi.generate_binary_structure(3, 1))[1]),
            "scope": "UNREVIEWED_CANDIDATE; prompt agreement is not independent accuracy"}


def propose(image, plan, destination, *, device):
    spec = _policy(plan)
    native, _ = _roi(image, plan)
    if spec.backend == "point-prototype":
        if device != "cpu" or spec.asset_sha256 != digest(Path(__file__)):
            raise ValueError("prototype requires CPU and exact implementation identity")
    else:
        device = resolve_device(device)
    grid = native if plan["inference_spacing_mm"] is None else _grid(
        native, plan["inference_spacing_mm"], plan["max_roi_voxels"])
    points = _points(grid, plan["positive_lps_mm"], plan["negative_lps_mm"])
    config = plan["backend_config"]
    fields = _distances(grid, points, config["distance_cap_mm"])
    mask = (_prototype(grid, points, fields, config) if spec.backend == "point-prototype"
            else _torchscript(grid, fields, spec, config, device))
    small = grid.with_data(mask.astype(np.uint32)*spec.labels[0], "label")
    mapped = small if grid is native else resample_to(
        small, native.spatial, native.shape, order=0, max_voxels=plan["max_roi_voxels"])
    out = np.zeros(image.shape, np.uint32)
    out[tuple(slice(a, b) for a, b in zip(plan["roi_start_xyz"], plan["roi_stop_xyz"]))] = mapped.data
    pred = image.with_data(out, "label")
    diagnostic = _diagnostics(image, pred, plan, spec)
    # Preserve the actual prediction even when prompts fail; no forced edits.
    write_evidence(destination, image, pred, spec, device=device,
                   configuration=plan, auxiliary=diagnostic)
    return diagnostic


def check_proposal(directory):
    root = Path(directory)
    report = check_evidence(root)
    plan = json.loads((root/"configuration.json").read_text(encoding="utf-8"))
    spec = _policy(plan)
    run = json.loads((root/"run.json").read_text(encoding="utf-8"))
    if (run["model"] != spec.to_dict() or run.get("parent_evidence_sha256") is not None
            or report["ground_truth_sha256"] is not None or (root/"review.json").exists()):
        raise ValueError("expected original unreviewed interactive candidate")
    image = read_volume(root/"input.npz")
    pred = read_volume(root/"prediction.npz", "label")
    actual = _diagnostics(image, pred, plan, spec)
    if actual != json.loads((root/"auxiliary.json").read_text(encoding="utf-8")):
        raise ValueError("independently recomputed prompt diagnostics differ")
    return actual


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("catalog")
    a = sub.add_parser("propose")
    a.add_argument("image")
    a.add_argument("plan")
    a.add_argument("output")
    a.add_argument("--device", required=True)
    a = sub.add_parser("check")
    a.add_argument("directory")
    args = p.parse_args(argv)
    if args.command == "catalog":
        result = catalog()
    elif args.command == "propose":
        result = propose(read_volume(args.image), json.loads(Path(args.plan).read_text(encoding="utf-8")),
                         args.output, device=args.device)
    else:
        result = check_proposal(args.directory)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
