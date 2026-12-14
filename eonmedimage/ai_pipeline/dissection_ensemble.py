"""Frozen local multi-model dissection inference and independent vote calibration.

Development data, a separate calibration cohort and final test groups are
kept distinct. No training, model selection, clinical approval or upload.
"""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from ..exchange.bundle import digest, dump_json
from ..io.volume import read_volume
from .calibration import vote_confidence, fit_vote_calibration, evaluate_vote_calibration
from .contracts import ModelSpec, fingerprint, numeric_image_fingerprint, resolve_device
from .dataset import load_manifest
from .evidence import check_evidence, write_evidence
from .native_pair import archive_pair, verify_archive

LABELS = {"true_lumen": 1, "false_lumen": 2, "flap": 3, "tear": 4, "wall": 5, "thrombus": 6}
IDS = tuple(LABELS.values())


def _read(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _model(entry):
    if not isinstance(entry, dict) or set(entry) != {"name", "run", "receipt_sha256", "development_manifest"}:
        raise ValueError("explicit training run and development identity required")
    if not isinstance(entry["name"], str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,48}", entry["name"]):
        raise ValueError("invalid local model name")
    run = Path(entry["run"])
    receipt = run/"receipt.json"
    if run.is_symlink() or digest(receipt) != entry["receipt_sha256"]:
        raise ValueError("training receipt identity differs")
    r = _read(receipt)
    if r.get("schema") == "eonmedimage.ai.partial-hpc.v2.final":
        from .partial_hpc_pipeline import verify_final
        if (run.name != "final" or run.parent.is_symlink()
                or r["input_sha256"]["dataset"] != digest(entry["development_manifest"])
                or verify_final(run.parent,r["contract_sha256"]) != r
                or digest(receipt) != entry["receipt_sha256"]):
            raise ValueError("HPC v2 export does not match its frozen epoch chain")
        return r, ModelSpec("partial-dissection", entry["name"], "hpc2", r["assets"]["model.pt"],
                            "CT_BODY", IDS, ())
    if r.get("schema") == "eonmedimage.ai.partial-hpc.v1.final":
        from .partial_hpc import verify_final
        if (run.name != "final" or run.parent.is_symlink()
                or r["input_sha256"]["dataset"] != digest(entry["development_manifest"])
                or verify_final(run.parent,r["contract_sha256"]) != r
                or digest(receipt) != entry["receipt_sha256"]):
            raise ValueError("HPC final export does not match its frozen epoch chain")
        return r, ModelSpec("partial-dissection", entry["name"], "hpc1", r["assets"]["model.pt"],
                            "CT_BODY", IDS, ())
    if r.get("schema") == "eonmedimage.ai.partial-training.v2":
        from .partial_resume import verify_final
        if (run.name != "final" or run.parent.is_symlink()
                or r["input_sha256"]["dataset"] != digest(entry["development_manifest"])
                or verify_final(run.parent,r["contract_sha256"]) != r
                or digest(receipt) != entry["receipt_sha256"]):
            raise ValueError("v2 final export does not match its frozen epoch chain")
        return r, ModelSpec("partial-dissection", entry["name"], "2", r["assets"]["model.pt"],
                            "CT_BODY", IDS, ())
    if (r.get("schema") != "eonmedimage.ai.partial-training.v1"
            or r.get("state") != "TRAINED_DEVELOPMENT_NOT_HELD_OUT_QUALIFIED"
            or r["input_sha256"]["dataset"] != digest(entry["development_manifest"])
            or set(r["assets"]) != {"encoder.pt", "model.pt"}):
        raise ValueError("expected frozen development training receipt")
    for name, sha in r["assets"].items():
        p = run/name
        if p.is_symlink() or not p.is_file() or digest(p) != sha:
            raise ValueError("trained model assets differ")
    code = r["code_sha256"]
    expected = {"partial_training.py", "multiscale.py", "patch_training.py",
                "dataset.py", "contracts.py", "dissection_research.py"}
    if set(code) != expected or any(digest(Path(__file__).parent/k) != v for k, v in code.items()):
        raise ValueError("training implementation differs; use its pinned code")
    return r, ModelSpec("partial-dissection", entry["name"], "1", r["assets"]["model.pt"],
                        "CT_BODY", IDS, ())


def _image(case, budget):
    if digest(case.image) != case.image_sha256:
        raise ValueError("image identity differs")
    image = read_volume(case.image)
    if math.prod(image.shape) > budget:
        raise ValueError("case voxel budget exceeded")
    return image


def _prepare(spec_path):
    sha = digest(spec_path)
    doc = _read(spec_path)
    fields = {"schema", "evaluation_manifest", "declarations", "models", "device",
              "inference", "bins", "min_bin_voxels", "min_dice", "min_groups",
              "min_positive_groups", "max_total_roi_voxels"}
    if set(doc) != fields or doc["schema"] != "eonmedimage.ai.dissection-ensemble.v1":
        raise ValueError("explicit ensemble study specification required")
    if (not isinstance(doc["models"], list) or not 2 <= len(doc["models"]) <= 8
            or type(doc["min_groups"]) is not int or doc["min_groups"] < 1
            or type(doc["max_total_roi_voxels"]) is not int or doc["max_total_roi_voxels"] < 1
            or type(doc["bins"]) is not int or not 2 <= doc["bins"] <= 100
            or type(doc["min_bin_voxels"]) is not int or doc["min_bin_voxels"] < 1
            or type(doc["min_dice"]) not in (int, float) or not 0 <= doc["min_dice"] <= 1):
        raise ValueError("invalid model count or explicit evaluation gates")
    limits = doc["min_positive_groups"]
    if (not isinstance(limits, dict) or set(limits) != set(LABELS)
            or any(type(v) is not int or v < 1 for v in limits.values())):
        raise ValueError("positive group coverage required for all six classes")
    inf = doc["inference"]
    if (set(inf) != {"roi_size", "overlap", "max_host_bytes", "max_case_voxels"}
            or not isinstance(inf["roi_size"], list) or len(inf["roi_size"]) != 3
            or any(type(v) is not int or v < 2 for v in inf["roi_size"])
            or math.prod(inf["roi_size"]) > 2000000
            or type(inf["overlap"]) not in (int, float) or not 0 <= inf["overlap"] < 1
            or any(type(inf[k]) is not int or inf[k] < 1 for k in ("max_host_bytes", "max_case_voxels"))):
        raise ValueError("explicit bounded inference policy required")
    models = [_model(e) for e in doc["models"]]
    if len({m.model_id for _, m in models}) != len(models) or len({m.asset_sha256 for _, m in models}) != len(models):
        raise ValueError("distinct model names and checkpoint identities required")
    # Check development vs evaluation group and numeric image identities.
    # Do not open held-out references until the test phase.
    development_groups, development_images, checked = set(), set(), set()
    for e in doc["models"]:
        d = digest(e["development_manifest"])
        if d in checked:
            continue
        checked.add(d)
        cases = load_manifest(e["development_manifest"], verify=False)
        if {c.split for c in cases} != {"train", "validation"}:
            raise ValueError("development-only training identity required")
        for c in cases:
            development_groups.add(c.group)
            development_images.add(numeric_image_fingerprint(_image(c, inf["max_case_voxels"])))
    evaluation = Path(doc["evaluation_manifest"])
    cases = load_manifest(evaluation, verify=False)
    if {c.split for c in cases} != {"validation", "test"}:
        raise ValueError("separate validation (calibration) and final test cohorts required")
    seen = set()
    for c in cases:
        key = numeric_image_fingerprint(_image(c, inf["max_case_voxels"]))
        if c.group in development_groups or key in development_images or key in seen:
            raise ValueError("development/calibration/test group or numeric image leakage")
        seen.add(key)
    if any(len({c.group for c in cases if c.split == s}) < doc["min_groups"] for s in ("validation", "test")):
        raise ValueError("insufficient independent calibration or test groups")
    dec = _read(doc["declarations"])
    if (set(dec) != {"schema", "class_ids", "cases"} or dec["schema"] != "eonmedimage.ai.ensemble-reference.v1"
            or dec["class_ids"] != LABELS or set(dec["cases"]) != {c.id for c in cases}):
        raise ValueError("exact fully annotated evaluation declaration required")
    for c in cases:
        r = dec["cases"][c.id]
        if (set(r) != {"reviewed", "image_sha256", "reference_sha256", "states", "roi", "roi_sha256"}
                or r["reviewed"] is not True or r["image_sha256"] != c.image_sha256
                or r["reference_sha256"] != c.reference_sha256 or set(r["states"]) != set(LABELS)
                or any(v not in ("present", "absent") for v in r["states"].values())):
            raise ValueError("unknown/partial evaluation labels cannot qualify exclusive classes")
        p = Path(r["roi"])
        if p.is_symlink() or not p.is_file() or digest(p) != r["roi_sha256"]:
            raise ValueError("explicit calibration/scoring ROI identity differs")
    contract = {"schema": "eonmedimage.ai.dissection-ensemble.run.v1", "spec_sha256": sha,
                "evaluation_sha256": digest(evaluation), "declarations_sha256": digest(doc["declarations"]),
                "models": [m.to_dict() for _, m in models], "implementation_sha256": digest(Path(__file__))}
    return doc, models, cases, dec, contract


def _predict(image, entry, training, spec, inf, device):
    import torch
    from .partial_training import DissectionNet
    from .streaming import streaming_infer
    checkpoint = Path(entry["run"])/"model.pt"
    if digest(checkpoint) != spec.asset_sha256:
        raise ValueError("model checkpoint changed")
    model = DissectionNet(training["policy"]["channels"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    mean, std = training["policy"]["mean"], training["policy"]["std"]
    # Small full-image inference needs only PyTorch. Larger cases use
    # the existing bounded sliding-window MONAI implementation.
    if tuple(inf["roi_size"]) == image.shape:
        if math.prod(image.shape)*(8*7+32) > inf["max_host_bytes"]:
            raise ValueError("estimated host inference memory exceeds budget")
        x = ((image.data.astype(np.float64)-mean)/std).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite normalized input")
        with torch.inference_mode():
            y = model.to(device).eval()(torch.from_numpy(x[None, None]).to(device))
        if tuple(y.shape) != (1, 7, *image.shape) or not torch.isfinite(y).all():
            raise ValueError("invalid native full-grid logits")
        pred = image.with_data(y.argmax(1)[0].cpu().numpy().astype(np.uint32), "label")
    else:
        pred = streaming_infer(image, model, classes=7, roi_size=inf["roi_size"], mean=mean, std=std,
                               device=device, overlap=inf["overlap"], max_host_bytes=inf["max_host_bytes"])
    if digest(checkpoint) != spec.asset_sha256:
        raise ValueError("model changed during inference")
    return pred


def study(spec_path, destination, *, verify_only=False, expected_sha256=None):
    doc, models, cases, declarations, contract = _prepare(spec_path)
    root = Path(destination).absolute()
    if root.is_symlink():
        raise ValueError("unsafe study directory")
    if verify_only:
        if expected_sha256 is None or _read(root/"contract.json") != contract:
            raise ValueError("matching frozen study and externally saved result SHA required")
        device = doc["device"]
    else:
        if root.exists():
            raise FileExistsError(root)
        device = resolve_device(doc["device"])
        if device != doc["device"]:
            raise ValueError("use an explicit canonical device")
        root.mkdir(parents=True, exist_ok=False)
        dump_json(root/"contract.json", contract)
    rows = []
    def samples(split):
        coverage = {k: set() for k in LABELS}
        total = 0
        for c in (c for c in cases if c.split == split):
            image, ref = c.load()
            declaration = declarations["cases"][c.id]
            observed = set(map(int, np.unique(ref.data)))
            if not observed <= {0, *IDS}:
                raise ValueError("unknown reference vocabulary")
            for k, label in LABELS.items():
                if (label in observed) != (declaration["states"][k] == "present"):
                    raise ValueError("complete reference declaration conflicts with actual labels")
                if label in observed:
                    coverage[k].add(c.group)
            roi_path = Path(declaration["roi"])
            if digest(roi_path) != declaration["roi_sha256"]:
                raise ValueError("ROI changed")
            roi = read_volume(roi_path, "mask")
            if roi.shape != image.shape or not roi.spatial.same(image.spatial) or not roi.data.any():
                raise ValueError("explicit nonempty physical ROI required")
            total += int(np.count_nonzero(roi.data))
            if total > doc["max_total_roi_voxels"]:
                raise ValueError("aggregate calibration/test ROI exceeds budget")
            predictions, scores = [], {}
            for entry, (training, model) in zip(doc["models"], models):
                pack = root/split/c.id/model.model_id
                cfg = {"receipt_sha256": entry["receipt_sha256"], "inference": doc["inference"]}
                if not verify_only:
                    pred = _predict(image, entry, training, model, doc["inference"], device)
                    write_evidence(pack, image, pred, model, ground_truth=ref,
                                   min_dice=doc["min_dice"], configuration=cfg, device=device)
                r = check_evidence(pack)
                run = _read(pack/"run.json")
                if (run["model"] != model.to_dict() or run["device_requested"] != device
                        or run.get("parent_evidence_sha256") is not None or (pack/"review.json").exists()
                        or r["input_sha256"] != fingerprint(image) or r["ground_truth_sha256"] != fingerprint(ref)
                        or r["policy"] != {"min_dice": doc["min_dice"], "max_components": {}}
                        or _read(pack/"configuration.json") != cfg):
                    raise ValueError("prediction pack identity differs from frozen study")
                pred = read_volume(pack/"prediction.npz", "label")
                if fingerprint(pred) != r["prediction_sha256"]:
                    raise ValueError("prediction changed after evidence check")
                predictions.append(pred)
                scores[model.model_id] = {"evidence_sha256": digest(pack/"manifest.json"),
                                          "passed": r["passed"], "metrics": r["metrics"]}
            winner, confidence, ties, _ = vote_confidence(image, predictions, IDS)
            rows.append({"split": split, "case": c.id, "models": scores,
                         "roi_voxels": int(np.count_nonzero(roi.data)),
                         "roi_abstentions": int(np.count_nonzero(ties.data & roi.data)),
                         "roi_sha256": declaration["roi_sha256"]})
            yield c.id, c.group, ref, winner, confidence, roi
        if any(len(coverage[k]) < n for k, n in doc["min_positive_groups"].items()):
            raise ValueError("insufficient positive group coverage for "+split)
    ensemble_id = digest(root/"contract.json")
    calibration = fit_vote_calibration(samples("validation"), ensemble_id=ensemble_id,
                                        bins=doc["bins"], min_bin_voxels=doc["min_bin_voxels"])
    if verify_only:
        if _read(root/"calibration.json") != calibration:
            raise ValueError("stored calibration differs from recomputation")
    else:
        # Freeze calibration before the first held-out reference is read.
        archive_pair(root/"calibration.json", calibration)
    scored = evaluate_vote_calibration(samples("test"), calibration, ensemble_id=ensemble_id)
    if (digest(spec_path) != contract["spec_sha256"]
            or digest(doc["evaluation_manifest"]) != contract["evaluation_sha256"]
            or digest(doc["declarations"]) != contract["declarations_sha256"]):
        raise ValueError("frozen study inputs changed")
    result = {"schema": "eonmedimage.ai.dissection-ensemble.result.v1",
              "contract_sha256": ensemble_id, "calibration_sha256": digest(root/"calibration.json"),
              "cases": rows, "held_out_calibration": scored,
              "all_test_model_dice_gates_passed": all(
                  r["passed"] for c in rows if c["split"] == "test" for r in c["models"].values()),
              "scope": "voxel vote correctness on explicit ROIs; ties abstain; no clinical confidence or model superiority claim"}
    if verify_only:
        sha = verify_archive(root/"result.json", expected_sha256, result)
    else:
        sha = archive_pair(root/"result.json", result)
    return {"result_sha256": sha, **result}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec")
    p.add_argument("output")
    p.add_argument("--verify-sha256")
    a = p.parse_args(argv)
    result = study(a.spec, a.output, verify_only=a.verify_sha256 is not None, expected_sha256=a.verify_sha256)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["all_test_model_dice_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
