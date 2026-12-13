"""Partial-label dissection segmentation and explicit local encoder transfer.

Research-only, mutually exclusive voxel classes. No unannotated structure
is converted into a definite background target. The development manifest
must contain only train and validation groups; no held-out scoring here.
"""
import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..exchange.bundle import digest, dump_json
from .contracts import numeric_image_fingerprint, resolve_device
from .dataset import load_manifest
from .multiscale import VascularMultiScaleNet
from .patch_training import _patches
from .dissection_research import CLASSES, STATES

LABELS = dict(zip(CLASSES, range(1, 7)))


def partial_loss(logits, target, exhaustive, *, dice_weight=1., thin_weight=2.,
                 thin_ids=(3, 4)):
    """Marginal CE on allowed classes + Dice over known voxels.

    Positive labels are trusted mutually exclusive assignments. For a
    zero label, the allowed set is background plus nonexhaustive classes.
    An exhaustive class is declared present or explicitly absent.
    """
    if (logits.ndim != 5 or not logits.is_floating_point() or logits.shape[1] < 2
            or target.shape != (logits.shape[0], *logits.shape[2:])
            or target.dtype != torch.long or exhaustive.dtype != torch.bool
            or exhaustive.shape != logits.shape[:2] or not exhaustive[:, 0].all()
            or target.device != logits.device or exhaustive.device != logits.device
            or not torch.isfinite(logits).all() or (target < 0).any()
            or (target >= logits.shape[1]).any()):
        raise ValueError("valid logits, target and per-case exhaustive class flags required")
    if (any(type(w) not in (int, float) or not math.isfinite(w) or w < 0
            for w in (dice_weight, thin_weight))
            or len(set(thin_ids)) != len(thin_ids)
            or any(type(k) is not int or not 0 < k < logits.shape[1] for k in thin_ids)):
        raise ValueError("invalid explicit loss policy")
    z = logits.float()
    log_total = torch.logsumexp(z, dim=1)
    exact = z.gather(1, target[:, None]).squeeze(1)
    allowed = ~exhaustive
    allowed = allowed.clone()
    allowed[:, 0] = True
    marginal = torch.logsumexp(z.masked_fill(~allowed[:, :, None, None, None], -torch.inf), dim=1)
    positive = target > 0
    # If every foreground is nonexhaustive, zero-valued voxels contain no
    # information. Exclude them from the mean, not just the numerator.
    informative = positive | exhaustive[:, 1:].any(1)[:, None, None, None]
    if not informative.any():
        return z.sum()*0.
    ce = log_total - torch.where(positive, exact, marginal)
    weight = torch.ones_like(ce)
    for k in thin_ids:
        weight = weight + thin_weight*(target == k)
    loss = (ce[informative]*weight[informative]).sum()/weight[informative].sum()
    if dice_weight:
        probs = z.softmax(1)
        terms = []
        for k in range(1, z.shape[1]):
            truth = target == k
            present = truth.flatten(1).any(1)
            if not present.any():
                continue
            known = positive | exhaustive[:, k, None, None, None]
            a = (probs[:, k]*known)[present].flatten(1)
            b = truth[present].flatten(1).to(a.dtype)
            terms.append((1-(2*(a*b).sum(1)+1e-6)/(a.sum(1)+b.sum(1)+1e-6)).mean())
        if terms:
            loss = loss + dice_weight*torch.stack(terms).mean()
    return loss


class PointwiseLoRA(nn.Module):
    """Frozen Conv3d(1x1x1) with trainable low-rank residual."""
    def __init__(self, base, rank, alpha):
        super().__init__()
        if (not isinstance(base, nn.Conv3d) or base.kernel_size != (1, 1, 1)
                or base.groups != 1 or base.stride != (1, 1, 1)
                or base.padding != (0, 0, 0) or base.dilation != (1, 1, 1)
                or type(rank) is not int or not 1 <= rank <= min(base.in_channels, base.out_channels)
                or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0):
            raise ValueError("bounded rank and compatible pointwise Conv3d required")
        self.base = base.requires_grad_(False)
        self.a = nn.Conv3d(base.in_channels, rank, 1, bias=False)
        self.b = nn.Conv3d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
        self.scale = float(alpha/rank)

    def forward(self, x):
        return self.base(x)+self.b(self.a(x))*self.scale

    def merged(self):
        """Materialize an ordinary Conv3d for inference/export."""
        layer = nn.Conv3d(self.base.in_channels, self.base.out_channels, 1,
                          bias=self.base.bias is not None).to(self.base.weight)
        with torch.no_grad():
            delta = self.b.weight.flatten(1) @ self.a.weight.flatten(1)
            layer.weight.copy_(self.base.weight + self.scale*delta[:, :, None, None, None])
            if self.base.bias is not None:
                layer.bias.copy_(self.base.bias)
        return layer


class DissectionNet(nn.Module):
    """Multiscale shared encoder with separate anatomical logit heads."""
    def __init__(self, channels=8):
        super().__init__()
        if type(channels) is not int or not 4 <= channels <= 32:
            raise ValueError("bounded channel count required")
        base = VascularMultiScaleNet(7, channels=channels, dilations=(1, 2, 4))
        self.encoder = nn.ModuleDict({"stem": base.stem, "branches": base.branches, "fuse": base.fuse})
        self.lumen = nn.Conv3d(channels, 3, 1)  # bg, TL, FL
        # Three axis-oriented high-resolution kernels do not assume a
        # particular anatomical flap orientation.
        self.detail = nn.ModuleList([nn.Conv3d(channels, channels, k, padding=p)
                                     for k, p in (((1, 3, 3), (0, 1, 1)),
                                                  ((3, 1, 3), (1, 0, 1)),
                                                  ((3, 3, 1), (1, 1, 0)))])
        self.flap = nn.Conv3d(channels, 1, 1)
        self.tear = nn.Conv3d(channels*2, 1, 1)
        self.wall_thrombus = nn.Conv3d(channels, 2, 1)

    def forward(self, x):
        s = self.encoder["stem"](x)
        y = self.encoder["fuse"](torch.cat([s, *[m(s) for m in self.encoder["branches"]]], 1))+s
        detail = sum(F.gelu(m(s)) for m in self.detail)/3.
        return torch.cat([self.lumen(y), self.flap(y+detail),
                          self.tear(torch.cat([y, detail], 1)), self.wall_thrombus(y)], 1)


def configure_transfer(model, policy):
    if not isinstance(policy, dict) or policy.get("mode") not in ("scratch", "full", "frozen", "lora"):
        raise ValueError("explicit encoder transfer mode required")
    mode = policy["mode"]
    fields = {"mode"} if mode == "scratch" else {"mode", "encoder_path", "encoder_sha256"}
    if mode == "lora":
        fields |= {"rank", "alpha"}
    if set(policy) != fields:
        raise ValueError("explicit encoder identity and transfer policy required")
    if mode != "scratch":
        p = Path(policy["encoder_path"])
        if p.is_symlink() or not p.is_file() or digest(p) != policy["encoder_sha256"]:
            raise ValueError("trusted encoder checkpoint SHA256 differs")
        model.encoder.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
        if digest(p) != policy["encoder_sha256"]:
            raise ValueError("encoder changed while loading")
    if mode in ("frozen", "lora"):
        model.encoder.requires_grad_(False)
    if mode == "lora":
        fuse = model.encoder["fuse"]
        fuse[0] = PointwiseLoRA(fuse[0], policy["rank"], policy["alpha"])
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def _development(manifest, declaration, max_case_voxels):
    cases = load_manifest(manifest, verify=False)
    if {c.split for c in cases} != {"train", "validation"}:
        raise ValueError("development-only train/validation manifest required; no test access")
    doc = json.loads(Path(declaration).read_text(encoding="utf-8"))
    if (set(doc) != {"schema", "class_ids", "cases"} or
            doc["schema"] != "eonmedimage.ai.partial-development.v1" or doc["class_ids"] != LABELS
            or set(doc["cases"]) != {c.id for c in cases}):
        raise ValueError("explicit exact partial development declaration required")
    flags, seen, coverage = {}, set(), {s: {k: set() for k in CLASSES} for s in ("train", "validation")}
    for c in cases:
        row = doc["cases"][c.id]
        if (set(row) != {"reviewed", "image_sha256", "reference_sha256", "states"}
                or row["reviewed"] is not True or row["image_sha256"] != c.image_sha256
                or row["reference_sha256"] != c.reference_sha256
                or set(row["states"]) != set(CLASSES)):
            raise ValueError("annotation declaration identity differs")
        image, ref = c.load()
        if math.prod(image.shape) > max_case_voxels:
            raise ValueError("case voxel budget exceeded")
        key = numeric_image_fingerprint(image)
        if key in seen:
            raise ValueError("numeric duplicate image")
        seen.add(key)
        labels = set(map(int, np.unique(ref.data)))
        if not labels <= set(range(7)):
            raise ValueError("unknown reference class")
        exhaustive = [True]
        for name, idx in LABELS.items():
            state = row["states"][name]
            if state not in STATES or (idx in labels) != (state in ("present", "partial")):
                raise ValueError("label state conflicts with actual voxels")
            exhaustive.append(state in ("present", "absent"))
            if state in ("present", "partial"):
                coverage[c.split][name].add(c.group)
        flags[c.id] = exhaustive
    return cases, flags, {s: {k: len(v) for k, v in row.items()} for s, row in coverage.items()}


def train(manifest, declaration, policy_path, destination, *, device):
    """Actual bounded patch optimization, fixed validation, no implicit reruns."""
    inputs = {k: digest(p) for k, p in (("dataset", manifest), ("declaration", declaration),
                                       ("policy", policy_path))}
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    fields = {"channels", "transfer", "patch_size", "patches_per_case", "epochs", "learning_rate",
              "mean", "std", "seed", "foreground_fraction", "max_case_voxels",
              "dice_weight", "thin_weight", "min_positive_train_groups"}
    if set(policy) != fields:
        raise ValueError("explicit bounded training policy required")
    if (any(type(policy[k]) is not int or policy[k] < 1
            for k in ("epochs", "patches_per_case", "max_case_voxels"))
            or policy["epochs"] > 10000 or policy["patches_per_case"] > 10000
            or type(policy["seed"]) is not int or not 0 <= policy["seed"] < 2**32
            or not isinstance(policy["patch_size"], list) or len(policy["patch_size"]) != 3
            or any(type(n) is not int or n < 2 for n in policy["patch_size"])
            or math.prod(policy["patch_size"]) > 2000000
            or any(type(policy[k]) not in (int, float) or not math.isfinite(policy[k])
                   for k in ("learning_rate", "mean", "std", "foreground_fraction", "dice_weight", "thin_weight"))
            or min(policy["learning_rate"], policy["std"]) <= 0
            or not 0 <= policy["foreground_fraction"] <= 1
            or min(policy["dice_weight"], policy["thin_weight"]) < 0):
        raise ValueError("invalid numeric training policy")
    limits = policy["min_positive_train_groups"]
    if (not isinstance(limits, dict) or set(limits) != set(CLASSES)
            or any(type(n) is not int or n < 0 for n in limits.values())):
        raise ValueError("explicit class coverage targets required")
    cases, flags, coverage = _development(manifest, declaration, policy["max_case_voxels"])
    if any(coverage["train"][k] < n for k, n in limits.items()):
        raise ValueError("insufficient declared positive training groups")
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    device = resolve_device(device)
    torch.manual_seed(policy["seed"])
    model = DissectionNet(policy["channels"])
    counts = configure_transfer(model, policy["transfer"])
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=policy["learning_rate"])
    patch_policy = {**policy, "loss": {"kind": "ce"}, "foreground_sampling": "class"}
    history, best, saved = [], float("inf"), None
    for epoch in range(1, policy["epochs"]+1):
        row = {"epoch": epoch}
        for split in ("train", "validation"):
            training = split == "train"
            model.train(training)
            rng = np.random.default_rng(np.random.SeedSequence([policy["seed"], epoch if training else 0, int(training)]))
            values, skipped = [], 0
            for c in (c for c in cases if c.split == split):
                image, labels = c.load()
                ex = torch.tensor([flags[c.id]], dtype=torch.bool, device=device)
                for x, y in _patches(image, labels, patch_policy, rng, validation=not training):
                    if not y.any() and not ex[:, 1:].any():
                        skipped += 1
                        continue
                    x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
                    if training:
                        opt.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(training):
                        loss = partial_loss(model(x), y, ex, dice_weight=policy["dice_weight"],
                                            thin_weight=policy["thin_weight"])
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite partial-label loss")
                        if training:
                            loss.backward()
                            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                                raise ValueError("nonfinite partial-label gradients")
                            opt.step()
                    values.append(float(loss.detach().cpu()))
            if not values:
                raise ValueError("no informative patches in "+split)
            row[split+"_loss"] = float(np.mean(values))
            row[split+"_informative_patches"] = len(values)
            row[split+"_skipped_uninformative"] = skipped
        history.append(row)
        if row["validation_loss"] < best:
            best = row["validation_loss"]
            saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if any(digest(p) != inputs[k] for k, p in (("dataset", manifest), ("declaration", declaration), ("policy", policy_path))):
        raise ValueError("training inputs changed")
    model.load_state_dict(saved)
    if policy["transfer"]["mode"] == "lora":
        fuse = model.encoder["fuse"]
        fuse[0] = fuse[0].merged()
    model.cpu().eval()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".partial-training-", dir=dest.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        torch.save(model.state_dict(), stage/"model.pt")
        torch.save(model.encoder.state_dict(), stage/"encoder.pt")
        result = {"schema": "eonmedimage.ai.partial-training.v1",
                  "state": "TRAINED_DEVELOPMENT_NOT_HELD_OUT_QUALIFIED",
                  "input_sha256": inputs, "code_sha256": {p: digest(Path(__file__).parent/p)
                    for p in ("partial_training.py", "multiscale.py", "patch_training.py", "dataset.py",
                              "contracts.py", "dissection_research.py")},
                  "policy": policy, "device": device, "torch": str(torch.__version__),
                  "parameters": counts, "positive_group_coverage": coverage,
                  "history": history, "best_validation_loss": best,
                  "assets": {p.name: digest(p) for p in stage.iterdir()},
                  "scope": "development patch optimization; no full-image or clinical accuracy; unobserved classes remain unqualified"}
        dump_json(stage/"receipt.json", result)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        os.rename(stage, dest)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("development_manifest")
    p.add_argument("declaration")
    p.add_argument("policy")
    p.add_argument("output")
    p.add_argument("--device", required=True)
    a = p.parse_args(argv)
    result = train(a.development_manifest, a.declaration, a.policy, a.output, device=a.device)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
