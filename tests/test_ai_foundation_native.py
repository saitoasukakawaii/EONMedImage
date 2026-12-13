import numpy as np
import pytest

torch = pytest.importorskip("torch")
from eonmedimage.ai_pipeline import foundation_native as f
from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.exchange.bundle import digest


def plan(image, checkpoint, config, backend):
    return {"model": {"backend": backend, "model_id": "native-smoke",
                      "revision": "1", "asset_sha256": digest(checkpoint),
                      "modality": "CT_BODY", "labels": [7], "required": [7]},
            "roi_start_xyz": [0, 0, 0], "roi_stop_xyz": list(image.shape),
            "positive_lps_mm": [image.spatial.world([10, 11, 12]).tolist()],
            "negative_lps_mm": [image.spatial.world([2, 3, 4]).tolist()],
            "inference_spacing_mm": None, "max_source_voxels": 40000,
            "max_roi_voxels": 40000, "backend_config": config}


def test_actual_monai_architecture_point_inference(tmp_path, monkeypatch):
    monai = pytest.importorskip("monai")
    assert monai.__version__ == "1.5.1"
    from monai.networks.nets import vista3d132
    torch.set_num_threads(1)
    torch.manual_seed(3)
    p = tmp_path/"weights.pt"
    # Real MONAI architecture and native point forward, random weights
    # with a reduced encoder: not published VISTA pretrained accuracy.
    torch.save(vista3d132(encoder_embed_dim=8).state_dict(), p)
    image = ImageVolume(np.random.default_rng(3).normal(size=(32,)*3).astype(np.float32),
                        Spatial([10, 20, 30], [1., 2., 3.], np.diag([-1, 1, 1])))
    cfg = {"checkpoint": str(p), "state_key": None, "mean": 0., "std": 1.,
           "clip_range": None, "monai_version": "1.5.1", "encoder_embed_dim": 8,
           "prompt_class": None, "special_points": False}
    doc = plan(image, p, cfg, "vista3d-native")
    result = f.propose(image, doc, tmp_path/"run", device="cpu")
    assert result["native_backend"] == "vista3d-native"
    def never(*args, **kwargs):
        raise AssertionError("verification must not infer")
    monkeypatch.setattr(f, "_vista", never)
    assert f.check(tmp_path/"run") == result


def test_sam_native_decoder_contract():
    # An actual Torch forward using small stand-in encoder/decoder,
    # verifying shapes, coordinates, point labels and interpolation.
    class Encoder(torch.nn.Module):
        img_size = 8
        def forward(self, x):
            return x
    class Prompt(torch.nn.Module):
        def forward(self, *, points, boxes, masks):
            assert tuple(points[0].shape) == (1, 2, 3)
            assert points[1].tolist() == [[1, 0]]
            assert boxes is None and masks is None
            return points[0], points[1]
        def get_dense_pe(self):
            return torch.zeros(1)
    class Decoder(torch.nn.Module):
        def forward(self, *, image_embeddings, image_pe, sparse_prompt_embeddings,
                    dense_prompt_embeddings, multimask_output):
            assert multimask_output is False
            assert dense_prompt_embeddings.tolist() == [[1, 0]]
            return image_embeddings[:, :, ::2, ::2, ::2], torch.ones(1, 1)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.image_encoder, self.prompt_encoder, self.mask_decoder = Encoder(), Prompt(), Decoder()
    x = torch.ones(1, 1, 8, 8, 8)
    points = torch.tensor([[[2., 3., 4.], [1., 1., 1.]]])
    labels = torch.tensor([[1, 0]])
    assert torch.equal(f._sam_forward(Model(), x, points, labels), x)
    with pytest.raises(ValueError, match="cubic"):
        f._sam_forward(Model(), x[:, :, :4], points, labels)


def test_native_prompt_mapping_and_weight_hash(tmp_path):
    image = ImageVolume(np.ones((32,)*3, np.float32),
                        Spatial([10, 20, 30], [1., 2., 3.], np.diag([-1, 1, 1])))
    p = tmp_path/"weights.pt"
    torch.save({"model": {"w": torch.ones(1)}}, p)
    cfg = {"checkpoint": str(p), "state_key": "model", "mean": 0., "std": 1.,
           "clip_range": None, "monai_version": "1.5.1", "encoder_embed_dim": 8,
           "prompt_class": 133, "special_points": True}
    doc = plan(image, p, cfg, "vista3d-native")
    spec = f._policy(doc)
    points = f._points(image, doc["positive_lps_mm"], doc["negative_lps_mm"])
    _, coords, labels = f._inputs(image, points, cfg, "cpu", special=True)
    assert coords.tolist() == [[[10., 11., 12.], [2., 3., 4.]]]
    assert labels.tolist() == [[3, 2]]
    assert f._state(cfg, spec)["w"].item() == 1.
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        f._state(cfg, spec)
