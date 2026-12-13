import copy
import json

import numpy as np
import pytest

from eonmedimage.ai_pipeline import dissection_research as dr
from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.io.volume import write_volume


def dataset(tmp_path):
    ids = dict(zip(dr.CLASSES, range(1, 7)))
    a = np.zeros((7, 7, 7), np.uint8)
    a[1:3, 2:5, 1:6] = 1
    a[4:6, 2:5, 1:6] = 2
    cases, declarations = [], {}
    for i, split in enumerate(dr.SPLITS):
        src = ImageVolume(a.astype(float)+i)
        ref = src.with_data(a, "label")
        image, labels = tmp_path/f"i{i}.npz", tmp_path/f"r{i}.npz"
        write_volume(src, image)
        write_volume(ref, labels)
        case = {"id": f"C{i}", "group": f"G{i}", "split": split,
                "image": image.name, "reference": labels.name,
                "image_sha256": digest(image), "reference_sha256": digest(labels)}
        cases.append(case)
        states = {k: ("present" if k in ("true_lumen", "false_lumen") else "unknown") for k in dr.CLASSES}
        states["thrombus"] = "absent"
        declarations[case["id"]] = {"reviewed": True, "image_sha256": case["image_sha256"],
                                    "reference_sha256": case["reference_sha256"], "states": states}
    path, decl = tmp_path/"dataset.json", tmp_path/"decl.json"
    dump_json(path, {"schema": "eonmedimage.ai.dataset.v1", "cases": cases})
    doc = {"schema": "eonmedimage.ai.dissection-coverage.v1", "class_ids": ids,
           "cases": declarations, "min_positive_groups": {
               s: {k: int(k in ("true_lumen", "false_lumen")) for k in dr.CLASSES}
               for s in dr.SPLITS}}
    dump_json(decl, doc)
    return path, decl, doc


def test_unknown_is_not_confirmed_negative(tmp_path):
    path, decl, doc = dataset(tmp_path)
    result = dr.audit_coverage(path, decl)
    assert not result["exhaustive_declarations_and_requested_coverage_met"]
    assert result["coverage"]["test"]["flap"]["incomplete_groups"] == 1
    assert result["coverage"]["test"]["thrombus"]["fully_declared_negative_groups"] == 1
    assert result["coverage"]["test"]["flap"]["fully_declared_negative_groups"] == 0
    # A partially labelled class is still not exhaustive, even with positives.
    partial = copy.deepcopy(doc)
    partial["cases"]["C2"]["states"]["true_lumen"] = "partial"
    dump_json(decl, partial)
    p = dr.audit_coverage(path, decl)
    assert p["coverage"]["test"]["true_lumen"]["fully_declared_positive_groups"] == 0
    assert p["coverage"]["test"]["true_lumen"]["incomplete_groups"] == 1
    # An explicitly declared negative is not a claim of model accuracy.
    for row in doc["cases"].values():
        for k, state in row["states"].items():
            if state == "unknown":
                row["states"][k] = "absent"
    dump_json(decl, doc)
    assert dr.audit_coverage(path, decl)["exhaustive_declarations_and_requested_coverage_met"]
    doc["cases"]["C2"]["states"]["tear"] = "present"
    dump_json(decl, doc)
    with pytest.raises(ValueError, match="conflicts"):
        dr.audit_coverage(path, decl)


def test_candidate_geometry_and_external_masks():
    a = np.zeros((7, 7, 7), np.uint8)
    a[1:3, 2:5, 1:6] = 1
    a[4:6, 2:5, 1:6] = 2
    sp = Spatial([10, 20, 30], [1., 2., 3.], np.diag([-1, 1, 1]))
    labels = ImageVolume(a, sp, "label")
    envelope = labels.with_data(np.ones(a.shape, bool), "mask")
    wall = np.zeros(a.shape, bool)
    wall[0, 2:5, 1:6] = True
    r = dr.audit_candidates(labels, envelope, tl_id=1, fl_id=2, max_gap_mm=2.1,
                            balance_mm=.1, max_voxels=1000, max_surface_voxels=1000,
                            external_masks={"wall": labels.with_data(wall, "mask")})
    assert r["flap_gap"]["geometry"]["voxels"] == 15
    assert r["flap_gap"]["geometry"]["voxel_volume_mm3"] == 90.
    assert r["flap_gap"]["geometry"]["surface_status"] == "EDGE_MANIFOLD_CHECKED"
    assert not r["tear_contact_candidates"]["candidates"]
    assert r["external_candidates"]["thrombus"]["status"] == "NOT_SUPPLIED_NOT_CONFIRMED_ABSENCE"
    assert r["external_candidates"]["wall"]["geometry"]["source_fov_face_touches"] == [[0, 0]]
    r = dr.audit_candidates(labels, envelope, tl_id=1, fl_id=2, max_gap_mm=2.1,
                            balance_mm=.1, max_voxels=1000, max_surface_voxels=1,
                            external_masks={"thrombus": labels.with_data(a==1, "mask")})
    assert r["flap_gap"]["geometry"]["surface_status"] == "BUDGET_EXCEEDED"
    assert r["external_candidates"]["thrombus"]["overlap_existing_label_voxels"] > 0
    assert np.array_equal(labels.data, a)


def test_archive_and_verify(tmp_path, capsys):
    path, decl, _ = dataset(tmp_path)
    out = tmp_path/"audit.json"
    assert dr.main(["coverage", str(path), str(decl), str(out)]) == 2
    sha = json.loads(capsys.readouterr().out)["archive_sha256"]
    assert digest(out) == sha
    assert dr.main(["coverage", str(path), str(decl), str(out), "--verify-sha256", sha]) == 2
    assert digest(out) == sha
    with pytest.raises(FileExistsError):
        dr.main(["coverage", str(path), str(decl), str(out)])
