"""Explicit offline native SAM-Med3D / MONAI VISTA3D point inference.

These are direct model calls on an operator-defined physical ROI. They
are not the upstream bundle's automatic cropping/preprocessing recipe.
Only trusted local source and weights are supported, no downloads.
"""
import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from ..exchange.bundle import digest
from ..io.volume import read_volume
from ..preprocessing import resample_to
from .cascade import _grid
from .contracts import ModelSpec, inventory_digest, resolve_device
from .evidence import check_evidence, write_evidence
from .interactive import FIELDS, _points, _roi, _diagnostics


def _policy(plan):
    if not isinstance(plan, dict) or set(plan) != FIELDS:
        raise ValueError("explicit complete native point-prompt plan required")
    spec = ModelSpec(**plan["model"])
    if (len(spec.labels) != 1 or spec.backend not in ("sam-med3d-native", "vista3d-native")
            or (spec.backend == "vista3d-native" and spec.modality != "CT_BODY")):
        raise ValueError("native single-object point model and compatible modality required")
    for key in ("max_source_voxels", "max_roi_voxels"):
        if type(plan[key]) is not int or plan[key] < 1:
            raise ValueError("positive voxel budgets required")
    for key in ("positive_lps_mm", "negative_lps_mm"):
        pts = plan[key]
        if (not isinstance(pts, list) or not 1 <= len(pts) <= 128
                or any(not isinstance(p, list) or len(p) != 3
                       or any(type(v) not in (int, float) or not math.isfinite(v) for v in p)
                       for p in pts)):
            raise ValueError("explicit finite positive and negative LPS points required")
    spacing = plan["inference_spacing_mm"]
    if spacing is not None and (not isinstance(spacing, list) or len(spacing) != 3
                                or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                                       for v in spacing)):
        raise ValueError("explicit positive physical inference spacing required")
    cfg = plan["backend_config"]
    common = {"checkpoint", "state_key", "mean", "std", "clip_range"}
    extra = ({"source_root", "source_sha256", "architecture"} if spec.backend == "sam-med3d-native"
             else {"monai_version", "encoder_embed_dim", "prompt_class", "special_points"})
    if not isinstance(cfg, dict) or set(cfg) != common | extra:
        raise ValueError("explicit native model runtime configuration required")
    if (not isinstance(cfg["checkpoint"], str) or not cfg["checkpoint"]
            or cfg["state_key"] not in (None, "model", "model_state_dict", "state_dict")
            or any(type(cfg[k]) not in (int, float) or not math.isfinite(cfg[k]) for k in ("mean", "std"))
            or cfg["std"] <= 0):
        raise ValueError("invalid checkpoint or normalization configuration")
    clip = cfg["clip_range"]
    if clip is not None and (not isinstance(clip, list) or len(clip) != 2
                             or any(type(x) not in (int, float) or not math.isfinite(x) for x in clip)
                             or clip[0] >= clip[1]):
        raise ValueError("invalid explicit clipping range")
    if spec.backend == "sam-med3d-native":
        if (cfg["architecture"] not in ("vit_b", "vit_b_ori", "vit_l", "vit_h")
                or not isinstance(cfg["source_root"], str) or not cfg["source_root"]
                or not isinstance(cfg["source_sha256"], str) or len(cfg["source_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in cfg["source_sha256"])):
            raise ValueError("explicit SAM architecture and trusted source identity required")
    else:
        pc = cfg["prompt_class"]
        if (cfg["monai_version"] != "1.5.1"
                or type(cfg["encoder_embed_dim"]) is not int
                or cfg["encoder_embed_dim"] not in (8, 16, 32, 48)
                or pc is not None and (type(pc) is not int or not 1 <= pc <= 511)
                or type(cfg["special_points"]) is not bool):
            raise ValueError("explicit supported MONAI runtime and point semantics required")
    return spec


def _state(cfg, spec):
    import torch
    path = Path(cfg["checkpoint"])
    if path.is_symlink() or not path.is_file() or digest(path) != spec.asset_sha256:
        raise ValueError("native checkpoint identity differs")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if cfg["state_key"] is not None:
        weights = weights[cfg["state_key"]]
    if not isinstance(weights, dict) or not weights or any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in weights.items()):
        raise ValueError("expected explicit tensor state dictionary")
    if digest(path) != spec.asset_sha256:
        raise ValueError("checkpoint changed during loading")
    return weights


def _inputs(grid, points, cfg, device, *, special=False):
    import torch
    image = grid.data.astype(np.float64)
    if cfg["clip_range"] is not None:
        image = np.clip(image, *cfg["clip_range"])
    image = ((image-cfg["mean"])/cfg["std"]).astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError("nonfinite normalized model input")
    pos, neg = points
    coords = torch.tensor([pos+neg], dtype=torch.float32, device=device)
    labels = torch.tensor([([3 if special else 1]*len(pos))+([2 if special else 0]*len(neg))],
                          dtype=torch.long, device=device)
    return torch.from_numpy(image[None, None]).to(device), coords, labels


def _sam_forward(model, x, coords, labels):
    import torch
    from torch.nn import functional as F
    size = model.image_encoder.img_size
    if type(size) is not int or tuple(x.shape[-3:]) != (size,)*3:
        raise ValueError("SAM-Med3D requires its exact native cubic encoder size")
    with torch.inference_mode():
        embedding = model.image_encoder(x)
        sparse, dense = model.prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        low, _ = model.mask_decoder(image_embeddings=embedding,
                                    image_pe=model.prompt_encoder.get_dense_pe(),
                                    sparse_prompt_embeddings=sparse,
                                    dense_prompt_embeddings=dense,
                                    multimask_output=False)
        if (not isinstance(low, torch.Tensor) or low.ndim != 5 or tuple(low.shape[:2]) != (1, 1)
                or not low.is_floating_point() or not torch.isfinite(low).all()):
            raise ValueError("invalid SAM native low-resolution logits")
        return F.interpolate(low, size=x.shape[-3:], mode="trilinear", align_corners=False)


def _sam(grid, points, spec, cfg, device):
    # Run this in a fresh isolated interpreter, with an exported source
    # snapshot (not a mutable git checkout or a cached foreign package).
    root = Path(cfg["source_root"]).absolute()
    if inventory_digest(root) != cfg["source_sha256"]:
        raise ValueError("SAM source inventory differs")
    if any(k in sys.modules for k in ("segment_anything", "utils")):
        raise ValueError("SAM requires a fresh isolated interpreter without conflicting modules")
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("segment_anything")
        if not Path(module.__file__).resolve().is_relative_to(root.resolve()):
            raise ValueError("SAM imported from an unexpected location")
        model = module.sam_model_registry3D[cfg["architecture"]](checkpoint=None)
        model.load_state_dict(_state(cfg, spec), strict=True)
        model.to(device).eval()
        x, coords, labels = _inputs(grid, points, cfg, device)
        logits = _sam_forward(model, x, coords, labels)
    finally:
        sys.path.remove(str(root))
        sys.dont_write_bytecode = old_bytecode
    if inventory_digest(root) != cfg["source_sha256"]:
        raise ValueError("SAM source changed during execution")
    return logits


def _vista_forward(model, x, coords, labels, *, prompt_class):
    import torch
    prompt = None if prompt_class is None else torch.tensor([[prompt_class]], device=x.device)
    with torch.inference_mode():
        return model(x, point_coords=coords, point_labels=labels, prompt_class=prompt)


def _vista(grid, points, spec, cfg, device):
    import monai
    from monai.networks.nets import vista3d132
    if monai.__version__ != cfg["monai_version"]:
        raise ValueError("MONAI runtime version differs")
    if any(n < 32 or n % 16 for n in grid.shape):
        raise ValueError("VISTA single-patch dimensions must be multiples of 16 and at least 32")
    model = vista3d132(encoder_embed_dim=cfg["encoder_embed_dim"], in_channels=1)
    model.load_state_dict(_state(cfg, spec), strict=True)
    model.to(device).eval()
    x, coords, labels = _inputs(grid, points, cfg, device, special=cfg["special_points"])
    return _vista_forward(model, x, coords, labels, prompt_class=cfg["prompt_class"])


def propose(image, plan, destination, *, device):
    import torch
    spec = _policy(plan)
    if Path(destination).exists() or Path(destination).is_symlink():
        raise FileExistsError(destination)
    native, _ = _roi(image, plan)
    grid = native if plan["inference_spacing_mm"] is None else _grid(
        native, plan["inference_spacing_mm"], plan["max_roi_voxels"])
    points = _points(grid, plan["positive_lps_mm"], plan["negative_lps_mm"])
    device = resolve_device(device)
    cfg = plan["backend_config"]
    logits = (_sam(grid, points, spec, cfg, device) if spec.backend == "sam-med3d-native"
              else _vista(grid, points, spec, cfg, device))
    if (not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 1, *grid.shape)
            or not logits.is_floating_point() or not torch.isfinite(logits).all()):
        raise ValueError("invalid native binary logits; do not replace unavailable predictions with background")
    if digest(cfg["checkpoint"]) != spec.asset_sha256:
        raise ValueError("checkpoint changed during native inference")
    mask = (logits.detach().cpu().numpy()[0, 0] > 0)
    small = grid.with_data(mask.astype(np.uint32)*spec.labels[0], "label")
    mapped = small if grid is native else resample_to(small, native.spatial, native.shape,
                                                      order=0, max_voxels=plan["max_roi_voxels"])
    out = np.zeros(image.shape, np.uint32)
    out[tuple(slice(a, b) for a, b in zip(plan["roi_start_xyz"], plan["roi_stop_xyz"]))] = mapped.data
    pred = image.with_data(out, "label")
    report = _diagnostics(image, pred, plan, spec)
    report["native_backend"] = spec.backend
    write_evidence(destination, image, pred, spec, device=device, configuration=plan, auxiliary=report)
    return report


def check(directory):
    root = Path(directory)
    r = check_evidence(root)
    plan = json.loads((root/"configuration.json").read_text(encoding="utf-8"))
    spec = _policy(plan)
    run = json.loads((root/"run.json").read_text(encoding="utf-8"))
    if (run["model"] != spec.to_dict() or run.get("parent_evidence_sha256") is not None
            or r["ground_truth_sha256"] is not None or (root/"review.json").exists()):
        raise ValueError("original unreviewed native candidate required")
    result = _diagnostics(read_volume(root/"input.npz"), read_volume(root/"prediction.npz", "label"), plan, spec)
    result["native_backend"] = spec.backend
    if result != json.loads((root/"auxiliary.json").read_text(encoding="utf-8")):
        raise ValueError("native candidate diagnostics differ")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("propose")
    c.add_argument("image")
    c.add_argument("plan")
    c.add_argument("output")
    c.add_argument("--device", required=True)
    c = sub.add_parser("check")
    c.add_argument("directory")
    a = p.parse_args(argv)
    result = (propose(read_volume(a.image), json.loads(Path(a.plan).read_text(encoding="utf-8")),
                      a.output, device=a.device) if a.command == "propose" else check(a.directory))
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
