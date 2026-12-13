import json
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from eonmedimage.ai_pipeline import dissection_ensemble as e
from eonmedimage.ai_pipeline.partial_training import DissectionNet
from eonmedimage.core.image import ImageVolume
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest, dump_json


def fixtures(root):
    # Deliberately untrained synthetic checkpoint fixtures with different
    # state dicts and identical background predictions; not accuracy evidence.
    def dataset(name, splits, offset):
        rows, decl = [], {}
        for i, split in enumerate(splits):
            a = np.zeros((5,)*3, np.uint8)
            for k in range(1, 7):
                a[1+(k%2), 1+(k//2), 1+i] = k
            image = ImageVolume(a.astype(np.float32)+offset+i)
            p, q, r = (root/f"{name}{i}-{s}.npz" for s in ("image", "label", "roi"))
            write_volume(image, p)
            write_volume(image.with_data(a, "label"), q)
            write_volume(image.with_data(np.ones(a.shape, bool), "mask"), r)
            row = {"id": f"{name}{i}", "group": f"{name}Group{i}", "split": split,
                   "image": p.name, "reference": q.name, "image_sha256": digest(p),
                   "reference_sha256": digest(q)}
            rows.append(row)
            decl[row["id"]] = {"reviewed": True, "image_sha256": digest(p),
                "reference_sha256": digest(q), "states": {k: "present" for k in e.LABELS},
                "roi": str(r), "roi_sha256": digest(r)}
        path = root/f"{name}.json"
        dump_json(path, {"schema": "eonmedimage.ai.dataset.v1", "cases": rows})
        return path, decl
    dev, _ = dataset("Dev", ["train", "validation"], 0)
    ev, decl = dataset("Eval", ["validation", "test"], 100)
    declarations = root/"declarations.json"
    dump_json(declarations, {"schema": "eonmedimage.ai.ensemble-reference.v1",
                            "class_ids": e.LABELS, "cases": decl})
    entries = []
    for i in range(2):
        model = DissectionNet(4)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.lumen.bias[0] = 1+i
        folder = root/f"m{i}"
        folder.mkdir()
        torch.save(model.state_dict(), folder/"model.pt")
        torch.save(model.encoder.state_dict(), folder/"encoder.pt")
        receipt = folder/"receipt.json"
        dump_json(receipt, {"schema": "eonmedimage.ai.partial-training.v1",
            "state": "TRAINED_DEVELOPMENT_NOT_HELD_OUT_QUALIFIED",
            "input_sha256": {"dataset": digest(dev)},
            "assets": {p.name: digest(p) for p in folder.iterdir()},
            "policy": {"channels": 4, "mean": 0., "std": 1.},
            "code_sha256": {k: digest(e.Path(e.__file__).parent/k) for k in (
                "partial_training.py", "multiscale.py", "patch_training.py", "dataset.py",
                "contracts.py", "dissection_research.py")}})
        entries.append({"name": f"M{i}", "run": str(folder), "receipt_sha256": digest(receipt),
                        "development_manifest": str(dev)})
    path = root/"spec.json"
    dump_json(path, {"schema": "eonmedimage.ai.dissection-ensemble.v1", "models": entries,
        "evaluation_manifest": str(ev), "declarations": str(declarations), "device": "cpu",
        "inference": {"roi_size": [5, 5, 5], "overlap": .25, "max_host_bytes": 1000000,
                      "max_case_voxels": 1000},
        "bins": 5, "min_bin_voxels": 1, "min_dice": .8, "min_groups": 1,
        "min_positive_groups": {k: 1 for k in e.LABELS}, "max_total_roi_voxels": 1000})
    return path


def test_actual_inference_negative_results_and_verify(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    spec = fixtures(tmp_path)
    root = tmp_path/"study"
    r = e.study(spec, root)
    assert not r["all_test_model_dice_gates_passed"]
    assert len(r["cases"]) == 2 and r["held_out_calibration"]["coverage"] == 1.
    assert (root/"calibration.json").is_file()
    def never(*args, **kw):
        raise AssertionError("audit may not run inference")
    monkeypatch.setattr(e, "_predict", never)
    assert e.study(spec, root, verify_only=True, expected_sha256=r["result_sha256"]) == r
    with pytest.raises(FileExistsError):
        e.study(spec, root)


def test_unknown_annotation_blocks_before_inference(tmp_path):
    spec = fixtures(tmp_path)
    doc = json.loads(spec.read_text())
    decl = e.Path(doc["declarations"])
    d = json.loads(decl.read_text())
    d["cases"]["Eval1"]["states"]["flap"] = "unknown"
    dump_json(decl, d)
    with pytest.raises(ValueError, match="partial"):
        e.study(spec, tmp_path/"study")
    assert not (tmp_path/"study").exists()
