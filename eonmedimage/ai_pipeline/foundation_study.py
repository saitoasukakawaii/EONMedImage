"""Frozen, local native foundation-model case qualification.

The operator supplies image-only clicks; their independence is declared,
not inferred. Never manufacture clicks from reference masks or download
weights. One fresh subprocess per case isolates SAM's upstream imports.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from ..exchange.bundle import digest, dump_json
from ..io.volume import read_volume
from .contracts import fingerprint, inventory_digest, numeric_image_fingerprint
from .dataset import load_manifest
from .evidence import check_evidence
from .foundation_native import _policy, _state, check
from .native_pair import archive_pair, verify_archive
from .quality import audit

SCHEMA = "eonmedimage.ai.foundation-study.v1"


def _read(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _prepare(spec_path):
    spec_sha = digest(spec_path)
    doc = _read(spec_path)
    if set(doc) != {"schema", "dataset", "target_reference_id", "device",
                    "min_dice", "min_positive_groups", "timeout_s", "cases"} or doc["schema"] != SCHEMA:
        raise ValueError("explicit frozen qualification specification required")
    if (type(doc["target_reference_id"]) is not int or doc["target_reference_id"] < 1
            or type(doc["min_positive_groups"]) is not int or doc["min_positive_groups"] < 1
            or type(doc["min_dice"]) not in (int, float) or not 0 <= doc["min_dice"] <= 1
            or type(doc["timeout_s"]) is not int or not 1 <= doc["timeout_s"] <= 86400
            or not isinstance(doc["device"], str)
            or not isinstance(doc["cases"], dict)):
        raise ValueError("explicit bounded qualification policy required")
    cases = load_manifest(doc["dataset"], verify=False)
    if any(c.split != "test" for c in cases) or set(doc["cases"]) != {c.id for c in cases}:
        raise ValueError("exact separate test-only manifest and prompt cases required")
    plans, seen, common = {}, set(), None
    for c in cases:
        row = doc["cases"][c.id]
        if (set(row) != {"plan", "plan_sha256", "image_sha256", "prompt_source"}
                or row["image_sha256"] != c.image_sha256
                or row["prompt_source"] != "operator_image_only"
                or digest(row["plan"]) != row["plan_sha256"]):
            raise ValueError("explicit image-only prompt declaration and plan identity required")
        plan = _read(row["plan"])
        spec = _policy(plan)
        identity = (spec.to_dict(), plan["backend_config"], plan["inference_spacing_mm"])
        if common is not None and identity != common:
            raise ValueError("mixed model, normalization or inference spacing")
        common = identity
        if digest(c.image) != c.image_sha256:
            raise ValueError("source image identity differs")
        image = read_volume(c.image)
        if math.prod(image.shape) > plan["max_source_voxels"]:
            raise ValueError("source image exceeds budget")
        numeric = numeric_image_fingerprint(image)
        if numeric in seen:
            raise ValueError("duplicate numeric test images")
        seen.add(numeric)
        plans[c.id] = plan
    contract = {"schema": SCHEMA+".run", "spec_sha256": spec_sha,
                "dataset_sha256": digest(doc["dataset"]),
                "implementation_sha256": {k: digest(Path(__file__).parent/k) for k in (
                    "foundation_study.py", "foundation_native.py", "interactive.py",
                    "quality.py", "evidence.py", "contracts.py")},
                "python_sha256": digest(sys.executable)}
    if digest(spec_path) != spec_sha:
        raise ValueError("study specification changed")
    return doc, cases, plans, contract


def preflight(spec_path):
    """Actual local tensor-state inspection, not architecture or accuracy proof."""
    doc, cases, plans, contract = _prepare(spec_path)
    plan = plans[cases[0].id]
    spec, cfg = _policy(plan), plan["backend_config"]
    weights = _state(cfg, spec)
    import torch
    if any(v.is_floating_point() and not torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("nonfinite checkpoint tensor")
    if spec.backend == "sam-med3d-native":
        if inventory_digest(cfg["source_root"]) != cfg["source_sha256"]:
            raise ValueError("SAM source identity differs")
    else:
        import monai
        if monai.__version__ != cfg["monai_version"]:
            raise ValueError("MONAI version differs")
    return {"state": "LOCAL_CHECKPOINT_TENSORS_CHECKED_NOT_FORWARD_QUALIFIED",
            "contract": contract, "cases": len(cases), "tensor_count": len(weights),
            "tensor_elements": sum(v.numel() for v in weights.values()),
            "torch": str(torch.__version__), "scope": "no native forward or medical accuracy claim"}


def _infer(c, row, pack, device, timeout):
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1"})
    # Never preserve upstream stdout/stderr in a public artifact.
    result = subprocess.run([sys.executable, "-m", "eonmedimage.ai_pipeline.foundation_native",
                             "propose", str(c.image), row["plan"], str(pack),
                             "--device", device], env=env, timeout=timeout,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if result.returncode:
        raise RuntimeError("native inference subprocess failed")


def _score(c, plan, pack, doc):
    prompt = check(pack)
    r = check_evidence(pack)
    run = _read(pack/"run.json")
    spec = _policy(plan)
    if run["device_requested"] != doc["device"] or _read(pack/"configuration.json") != plan:
        raise ValueError("candidate does not match frozen runtime or prompt plan")
    # Only after inference: load the reference and map the declared target.
    image, ref = c.load()
    pred = read_volume(pack/"prediction.npz", "label")
    if r["input_sha256"] != fingerprint(image) or r["prediction_sha256"] != fingerprint(pred):
        raise ValueError("candidate identity differs from original case")
    target = ref.data == doc["target_reference_id"]
    gt = image.with_data(target.astype(np.uint32)*spec.labels[0], "label")
    scored = audit(image, pred, spec, ground_truth=gt, min_dice=doc["min_dice"])
    return {"case": c.id, "group": c.group, "evidence_sha256": digest(pack/"manifest.json"),
            "reference_positive": bool(target.any()), "passed": scored["passed"],
            "metrics": scored["metrics"], "prompt_diagnostics": prompt}


def study(spec_path, destination, *, reuse=False, verify_sha256=None):
    doc, cases, plans, contract = _prepare(spec_path)
    root = Path(destination).absolute()
    verify = verify_sha256 is not None
    if root.is_symlink():
        raise ValueError("unsafe study directory")
    if root.exists():
        if not (reuse or verify) or _read(root/"contract.json") != contract:
            raise ValueError("changed contract or missing explicit reuse")
        if not verify and (root/"result.json").exists():
            raise ValueError("completed study: use externally pinned verify-only")
    elif verify:
        raise ValueError("missing frozen study")
    else:
        root.mkdir(parents=True)
        dump_json(root/"contract.json", contract)
    lock = root/"RUNNING.lock"
    if verify:
        if lock.exists() or lock.is_symlink():
            raise ValueError("study is locked; inspect locally")
    else:
        with lock.open("x") as f:
            f.write(str(os.getpid()))
    try:
        rows = []
        for c in cases:
            pack = root/c.id
            failure = root/(c.id+".failure.json")
            if failure.exists() or failure.is_symlink():
                f = _read(failure)
                if (set(f) != {"case", "state", "error_type", "contract_sha256"}
                        or f["case"] != c.id or f["state"] != "NATIVE_INFERENCE_FAILED"
                        or f["contract_sha256"] != digest(root/"contract.json") or pack.exists()):
                    raise ValueError("ambiguous or invalid failure receipt")
                rows.append({**f, "passed": False, "failure_sha256": digest(failure)})
                continue
            if not pack.exists() and not pack.is_symlink():
                if verify:
                    raise ValueError("missing original inference evidence")
                try:
                    _infer(c, doc["cases"][c.id], pack, doc["device"], doc["timeout_s"])
                except Exception as exc:
                    # Partial candidate output is not adopted or deleted.
                    if pack.exists() or pack.is_symlink():
                        raise
                    f = {"case": c.id, "state": "NATIVE_INFERENCE_FAILED",
                         "error_type": type(exc).__name__, "contract_sha256": digest(root/"contract.json")}
                    archive_pair(failure, f)
                    rows.append({**f, "passed": False, "failure_sha256": digest(failure)})
                    continue
            rows.append(_score(c, plans[c.id], pack, doc))
        if digest(spec_path) != contract["spec_sha256"] or digest(doc["dataset"]) != contract["dataset_sha256"]:
            raise ValueError("study inputs changed")
        positives = {r["group"] for r in rows if r.get("reference_positive")}
        result = {"schema": SCHEMA+".result", "contract_sha256": digest(root/"contract.json"),
                  "cases": rows, "positive_scored_groups": len(positives),
                  "passed": all(r["passed"] for r in rows) and len(positives) >= doc["min_positive_groups"],
                  "scope": "operator-declared prompt protocol; local target-specific reference comparison, no clinical claim"}
        sha = (verify_archive(root/"result.json", verify_sha256, result) if verify
               else archive_pair(root/"result.json", result))
        return {"result_sha256": sha, **result}
    finally:
        if not verify:
            lock.unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("preflight")
    a.add_argument("spec")
    a = sub.add_parser("study")
    a.add_argument("spec")
    a.add_argument("output")
    a.add_argument("--reuse", action="store_true")
    a.add_argument("--verify-sha256")
    args = p.parse_args(argv)
    result = (preflight(args.spec) if args.command == "preflight" else
              study(args.spec, args.output, reuse=args.reuse, verify_sha256=args.verify_sha256))
    print(json.dumps(result, allow_nan=False))
    return 0 if args.command == "preflight" or result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
