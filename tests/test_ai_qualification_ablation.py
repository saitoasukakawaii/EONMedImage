import copy
import json

import numpy as np
import pytest

from eonmedimage.ai_pipeline import foundation_study as fs
from eonmedimage.ai_pipeline import partial_ablation as pa
from eonmedimage.core.image import ImageVolume
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest, dump_json


def _data(root, splits):
    rows = []
    for i, split in enumerate(splits):
        a = np.zeros((5, 5, 5), np.uint8)
        a[1:4, 1:4, 1:3] = 1
        a[1:4, 1:4, 3] = 2
        im = ImageVolume(a.astype(np.float32)+i)
        p, q = root/f"i{i}.npz", root/f"r{i}.npz"
        write_volume(im, p)
        write_volume(im.with_data(a, "label"), q)
        rows.append({"id": f"C{i}", "group": f"G{i}", "split": split,
                     "image": p.name, "reference": q.name, "image_sha256": digest(p),
                     "reference_sha256": digest(q)})
    manifest = root/"data.json"
    dump_json(manifest, {"schema": "eonmedimage.ai.dataset.v1", "cases": rows})
    return manifest, rows


def test_frozen_foundation_failure_and_replay(tmp_path, monkeypatch):
    from eonmedimage.ai_pipeline.foundation_native import _policy
    from eonmedimage.ai_pipeline.interactive import _diagnostics
    from eonmedimage.ai_pipeline.evidence import write_evidence
    from eonmedimage.io.volume import read_volume
    manifest, rows = _data(tmp_path, ["test", "test"])
    cases = {}
    for row in rows:
        plan = {"model": {"backend": "vista3d-native", "model_id": "fixture",
                          "revision": "1", "asset_sha256": "a"*64, "modality": "CT_BODY",
                          "labels": [7], "required": [7]},
                "roi_start_xyz": [0, 0, 0], "roi_stop_xyz": [5, 5, 5],
                "positive_lps_mm": [[2., 2., 1.]], "negative_lps_mm": [[0., 0., 0.]],
                "inference_spacing_mm": None, "max_source_voxels": 1000, "max_roi_voxels": 1000,
                "backend_config": {"checkpoint": "fixture.pt", "state_key": None, "mean": 0.,
                                   "std": 1., "clip_range": None, "monai_version": "1.5.1",
                                   "encoder_embed_dim": 8, "prompt_class": None, "special_points": False}}
        p = tmp_path/(row["id"]+".json")
        dump_json(p, plan)
        cases[row["id"]] = {"plan": str(p), "plan_sha256": digest(p), "image_sha256": row["image_sha256"],
                            "prompt_source": "operator_image_only"}
    spec = tmp_path/"study.json"
    dump_json(spec, {"schema": fs.SCHEMA, "dataset": str(manifest), "cases": cases,
                     "target_reference_id": 1, "device": "cpu", "min_dice": .8,
                     "min_positive_groups": 1, "timeout_s": 60})
    calls = []
    def fake(c, row, pack, device, timeout):
        calls.append(c.id)
        if c.id == "C1":
            raise RuntimeError("synthetic inference failure")
        image = read_volume(c.image)
        plan = json.loads(open(row["plan"]).read())
        model = _policy(plan)
        pred = image.with_data(np.where(image.data==1, 7, 0).astype(np.uint8), "label")
        report = _diagnostics(image, pred, plan, model)
        report["native_backend"] = model.backend
        write_evidence(pack, image, pred, model, configuration=plan, device=device, auxiliary=report)
    monkeypatch.setattr(fs, "_infer", fake)
    out = tmp_path/"run"
    r = fs.study(spec, out)
    assert not r["passed"] and calls == ["C0", "C1"]
    assert r["cases"][0]["passed"] and r["cases"][1]["state"] == "NATIVE_INFERENCE_FAILED"
    assert fs.study(spec, out, verify_sha256=r["result_sha256"]) == r
    assert calls == ["C0", "C1"]


def test_real_loss_ablation_and_reuse(tmp_path):
    torch = pytest.importorskip("torch")
    from eonmedimage.ai_pipeline.partial_training import LABELS
    torch.set_num_threads(1)
    manifest, rows = _data(tmp_path, ["train", "validation"])
    decl = tmp_path/"decl.json"
    dump_json(decl, {"schema": "eonmedimage.ai.partial-development.v1", "class_ids": LABELS,
        "cases": {r["id"]: {"reviewed": True, "image_sha256": r["image_sha256"],
                           "reference_sha256": r["reference_sha256"],
                           "states": {k: "present" if v<=2 else "unknown" for k,v in LABELS.items()}} for r in rows}})
    policy = {"channels": 4, "transfer": {"mode": "scratch"}, "patch_size": [5, 5, 5],
              "patches_per_case": 1, "epochs": 1, "learning_rate": .01, "mean": 0., "std": 1.,
              "seed": 2, "foreground_fraction": .5, "max_case_voxels": 1000,
              "dice_weight": 0., "thin_weight": 0.,
              "min_positive_train_groups": {k: int(v<=2) for k,v in LABELS.items()}}
    a, b = tmp_path/"base.json", tmp_path/"dice.json"
    dump_json(a, policy)
    dump_json(b, {**policy, "dice_weight": 1.})
    spec = tmp_path/"ablation.json"
    dump_json(spec, {"schema": pa.SCHEMA, "contrast": "loss", "dataset": str(manifest),
                     "declaration": str(decl), "device": "cpu",
                     "policies": {"baseline": str(a), "dice": str(b)}})
    root = tmp_path/"ablation"
    frozen = pa.create(spec, root)
    sha = frozen["plan_sha256"]
    assert not pa.status(root, sha)["all_assets_checked"]
    first = pa.run_arm(root, sha, "baseline")
    assert pa.run_arm(root, sha, "baseline") == first
    pa.run_arm(root, sha, "dice")
    result = pa.status(root, sha)
    assert result["all_assets_checked"] and result["matched_optimizer_updates"]
    dump_json(b, {**policy, "dice_weight": 1., "epochs": 2})
    with pytest.raises(ValueError, match="unmatched"):
        pa.status(root, sha)
