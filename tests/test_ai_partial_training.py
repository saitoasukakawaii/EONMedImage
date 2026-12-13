import math
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from eonmedimage.ai_pipeline.partial_training import (partial_loss, PointwiseLoRA,
    DissectionNet, configure_transfer, train, LABELS)
from eonmedimage.core.image import ImageVolume
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest, dump_json


def test_marginal_ce_and_unknown_gradients():
    z = torch.zeros(1, 3, 1, 1, 2, requires_grad=True)
    y = torch.tensor([[[[0, 1]]]])
    ex = torch.tensor([[True, True, False]])
    loss = partial_loss(z, y, ex, dice_weight=0, thin_ids=())
    assert float(loss) == pytest.approx((math.log(3/2)+math.log(3))/2)
    loss.backward()
    # Unknown class 2 at background is allowed; known class 1 is penalized.
    assert z.grad[0, 2, 0, 0, 0] < 0 < z.grad[0, 1, 0, 0, 0]
    assert z.grad[0, 1, 0, 0, 1] < 0
    full = torch.ones(1, 3, dtype=torch.bool)
    assert torch.allclose(partial_loss(z, y, full, dice_weight=0, thin_ids=()),
                          torch.nn.functional.cross_entropy(z, y))
    z2 = torch.randn(1, 3, 1, 1, 2, requires_grad=True)
    zero = partial_loss(z2, torch.zeros_like(y), torch.tensor([[True, False, False]]), thin_ids=())
    zero.backward()
    assert float(zero) == 0 and not torch.count_nonzero(z2.grad)


def test_lora_freeze_and_merge(tmp_path):
    torch.manual_seed(3)
    base = DissectionNet(4)
    path = tmp_path/"encoder.pt"
    torch.save(base.encoder.state_dict(), path)
    model = DissectionNet(4)
    counts = configure_transfer(model, {"mode": "lora", "encoder_path": str(path),
                                        "encoder_sha256": digest(path), "rank": 2, "alpha": 4.})
    assert counts["trainable"] < counts["total"]
    layer = model.encoder["fuse"][0]
    assert isinstance(layer, PointwiseLoRA) and not layer.base.weight.requires_grad
    x = torch.randn(1, layer.base.in_channels, 3, 3, 3)
    assert torch.equal(layer(x), layer.base(x))
    torch.nn.functional.mse_loss(layer(x), torch.ones_like(layer(x))).backward()
    assert layer.b.weight.grad.abs().sum() > 0 and layer.base.weight.grad is None
    with torch.no_grad():
        layer.b.weight.add_(.05)
    assert torch.allclose(layer(x), layer.merged()(x), atol=1e-6)
    out = model(torch.randn(1, 1, 5, 5, 5))
    assert out.shape == (1, 7, 5, 5, 5)


def test_real_development_training(tmp_path):
    torch.set_num_threads(1)
    rows, declarations = [], {}
    for i, split in enumerate(("train", "validation")):
        a = np.zeros((5, 5, 5), np.uint8)
        a[1:4, 1:4, 1:3] = 1
        a[1:4, 1:4, 3] = 2
        src = ImageVolume(a.astype(np.float32)*10+i)
        ref = src.with_data(a, "label")
        p, q = tmp_path/f"i{i}.npz", tmp_path/f"r{i}.npz"
        write_volume(src, p); write_volume(ref, q)
        row = {"id": f"C{i}", "group": f"G{i}", "split": split,
               "image": p.name, "reference": q.name, "image_sha256": digest(p),
               "reference_sha256": digest(q)}
        rows.append(row)
        declarations[row["id"]] = {"reviewed": True, "image_sha256": digest(p),
                                    "reference_sha256": digest(q),
                                    "states": {k: ("present" if j <= 2 else "unknown")
                                               for k, j in LABELS.items()}}
    manifest, declaration, policy = (tmp_path/k for k in ("dataset.json", "decl.json", "policy.json"))
    dump_json(manifest, {"schema": "eonmedimage.ai.dataset.v1", "cases": rows})
    dump_json(declaration, {"schema": "eonmedimage.ai.partial-development.v1",
                            "class_ids": LABELS, "cases": declarations})
    dump_json(policy, {"channels": 4, "transfer": {"mode": "scratch"},
        "patch_size": [5, 5, 5], "patches_per_case": 1, "epochs": 2,
        "learning_rate": .01, "mean": 0., "std": 10., "seed": 2, "foreground_fraction": .5,
        "max_case_voxels": 1000, "dice_weight": 1., "thin_weight": 2.,
        "min_positive_train_groups": {k: int(j <= 2) for k, j in LABELS.items()}})
    dest = tmp_path/"run"
    r = train(manifest, declaration, policy, dest, device="cpu")
    assert r["state"] == "TRAINED_DEVELOPMENT_NOT_HELD_OUT_QUALIFIED"
    assert len(r["history"]) == 2 and r["positive_group_coverage"]["train"]["flap"] == 0
    assert digest(dest/"model.pt") == r["assets"]["model.pt"]
    model = DissectionNet(4)
    model.load_state_dict(torch.load(dest/"model.pt", weights_only=True), strict=True)
    assert model(torch.zeros(1, 1, 5, 5, 5)).shape == (1, 7, 5, 5, 5)
    with pytest.raises(FileExistsError):
        train(manifest, declaration, policy, dest, device="cpu")
