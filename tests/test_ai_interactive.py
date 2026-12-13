import copy

import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.ai_pipeline import interactive as p
from eonmedimage.exchange.bundle import digest


def fixture():
    x = np.zeros((11, 9, 7), np.float32)
    x[3:8, 3:6, 2:5] = 100.
    image = ImageVolume(x, Spatial([20, 30, 40], [1., 2., 3.], np.diag([-1, 1, 1])))
    plan = {"model": {"backend": "point-prototype", "model_id": "click-baseline",
                     "revision": "1", "asset_sha256": p.catalog()["point_prompt_engines"]["point-prototype"]["asset_sha256"],
                     "modality": "CT_BODY", "labels": [9], "required": [9]},
            "roi_start_xyz": [1, 1, 1], "roi_stop_xyz": [10, 8, 6],
            "positive_lps_mm": [image.spatial.world([5, 4, 3]).tolist()],
            "negative_lps_mm": [image.spatial.world([2, 2, 2]).tolist()],
            "max_source_voxels": 1000, "max_roi_voxels": 1000,
            "inference_spacing_mm": None,
            "backend_config": {"intensity_scale": 100., "distance_cap_mm": 10., "spatial_weight": 0.}}
    return image, plan


def test_prototype_native_and_verify_only(tmp_path, monkeypatch):
    image, plan = fixture()
    root = tmp_path/"result"
    r = p.propose(image, plan, root, device="cpu")
    assert r["all_prompts_satisfied"] and not r["artificial_boundary_touches"]
    from eonmedimage.io.volume import read_volume
    pred = read_volume(root/"prediction.npz", "label")
    assert np.array_equal(pred.data == 9, image.data == 100)
    def never(*args, **kw):
        raise AssertionError("check must never infer")
    monkeypatch.setattr(p, "_prototype", never)
    assert p.check_proposal(root) == r
    with pytest.raises(ValueError, match="checksum"):
        (root/"auxiliary.json").write_text("{}")
        p.check_proposal(root)


def test_colliding_prompts_and_budget(tmp_path):
    image, plan = fixture()
    bad = copy.deepcopy(plan)
    bad["negative_lps_mm"] = bad["positive_lps_mm"]
    with pytest.raises(ValueError, match="collide"):
        p.propose(image, bad, tmp_path/"bad", device="cpu")
    bad = copy.deepcopy(plan)
    bad["max_roi_voxels"] = 1
    with pytest.raises(ValueError, match="ROI"):
        p.propose(image, bad, tmp_path/"bad", device="cpu")
    bad = copy.deepcopy(plan)
    bad["negative_lps_mm"] = [[1000., 1000., 1000.]]
    with pytest.raises(ValueError, match="outside"):
        p.propose(image, bad, tmp_path/"bad", device="cpu")


def test_physical_resampling(tmp_path):
    image, plan = fixture()
    plan["inference_spacing_mm"] = [2., 4., 6.]
    r = p.propose(image, plan, tmp_path/"coarse", device="cpu")
    assert p.check_proposal(tmp_path/"coarse") == r
    assert r["roi_shape_xyz"] == [9, 7, 5]


def test_actual_torchscript_prompt_abi(tmp_path):
    torch = pytest.importorskip("torch")
    image, plan = fixture()
    class Toy(torch.nn.Module):
        def forward(self, x):
            # Actual traced execution using the positive and negative maps.
            return torch.stack((x[:, 1], x[:, 2]), dim=1)
    model = tmp_path/"model.pt"
    torch.jit.trace(Toy(), torch.zeros(1, 3, 9, 7, 5)).save(str(model))
    plan["model"].update(backend="point-torchscript", asset_sha256=digest(model))
    plan["backend_config"] = {"model_path": str(model), "mean": 0., "std": 100., "distance_cap_mm": 10.}
    r = p.propose(image, plan, tmp_path/"out", device="cpu")
    assert r["all_prompts_satisfied"]
    assert p.check_proposal(tmp_path/"out") == r
    model.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="identity"):
        p.propose(image, plan, tmp_path/"bad", device="cpu")
