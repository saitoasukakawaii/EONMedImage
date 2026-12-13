import json

import numpy as np
import pytest

from eonmedimage.ai_pipeline import native_pair as pair
from eonmedimage.ai_pipeline.contracts import ModelSpec
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.ai_pipeline.evidence import write_evidence
from eonmedimage.exchange.bundle import digest, dump_json
from test_ai_box_cascade import _dataset


def _cohorts(tmp_path):
    manifest = _dataset(tmp_path)
    arms = []
    for i, name in enumerate(("baseline", "topology")):
        root = tmp_path/name
        root.mkdir()
        cfg = tmp_path/(name+".json")
        spec = ModelSpec("fixture", name, "1", str(i+1)*64, "CT_BODY", (1, 2), (1, 2))
        dump_json(cfg, {"model": spec.to_dict(), "config": {}})
        dump_json(root/"contract.json", {"schema": "eonmedimage.ai.cohort.v1",
            "dataset_sha256": digest(manifest), "model_config_sha256": digest(cfg),
            "device_requested": "cpu", "min_dice": .8, "min_cases": 2,
            "min_reference_cases": 2})
        for c in load_manifest(manifest):
            if c.split != "test":
                continue
            src, ref = c.load()
            data = ref.data.copy()
            if i and c.id == "Case_3":
                data[data == 2] = 1
            write_evidence(root/c.id, src, src.with_data(data, "label"), spec,
                           ground_truth=ref, min_dice=.8, configuration={})
        arms.extend((root, cfg))
    return (manifest, *arms)


def test_native_confusion_missing_class_and_archive(tmp_path):
    args = _cohorts(tmp_path)
    r = pair.audit_pair(*args, max_skeleton_voxels=100000)
    assert r["evidence_complete"] and not r["original_cohort_gates_passed"]
    row = r["cases"][0]
    assert row["case"] == "Case_3"
    m = row["variant"]["confusion_reference_rows_prediction_columns"]
    assert m[2][1] > 0 and m[2][2] == 0
    assert row["variant"]["labels"]["2"]["dice"] == 0.0
    assert row["variant"]["labels"]["2"]["hd95_mm"] is None
    assert row["variant"]["labels"]["2"]["centerline"]["status"] == "EMPTY_MASK"
    assert row["disagreement"]["disagree_voxels"] == m[2][1]
    assert row["disagreement"]["variant_only_wrong_voxels"] == m[2][1]
    assert r["paired_group_means"]["2"]["dice"]["variant_group_mean"] == .5
    assert r["paired_group_means"]["2"]["hd95_mm"]["variant_group_mean"] is None
    assert r["paired_group_means"]["2"]["hd95_mm"]["paired_cases_available"] == 1
    path = tmp_path/"audit.json"
    sha = pair.archive_pair(path, r)
    with pytest.raises(FileExistsError):
        pair.archive_pair(path, r)
    assert pair.verify_archive(path, sha, pair.audit_pair(*args, max_skeleton_voxels=100000)) == sha
    with pytest.raises(ValueError):
        pair.verify_archive(path, "0"*64, r)
    assert json.loads(path.read_text()) == r


def test_budget_and_missing_evidence_never_censor(tmp_path):
    args = _cohorts(tmp_path)
    r = pair.audit_pair(*args, max_skeleton_voxels=1)
    assert r["evidence_complete"]
    assert r["cases"][0]["baseline"]["labels"]["1"]["centerline"]["status"] == "BUDGET_EXCEEDED"
    assert r["paired_group_means"]["1"]["cldice"]["status"] == "INCOMPLETE_OR_UNDEFINED"
    import shutil
    shutil.rmtree(args[3]/"Case_4")
    missing = pair.audit_pair(*args, max_skeleton_voxels=100000)
    assert not missing["evidence_complete"]
    assert not missing["original_cohort_gates_passed"]
    assert len(missing["cases"]) == 2 and "error_type" in missing["cases"][1]
    assert missing["paired_group_means"]["1"]["dice"]["variant_group_mean"] is None


def test_skeleton_and_physical_disagreement():
    from eonmedimage.core.image import ImageVolume, Spatial
    a = np.zeros((9, 9, 12), dtype=bool)
    a[3:6, 3:6, 2:10] = True
    score = pair._centerline(a, a, 10000)
    assert score["status"] == "SCORED" and score["cldice"] == 1
    b = a.copy()
    b[3, 3, 2] = False
    spatial = Spatial([10, 20, 30], [2, 3, 4], np.diag([-1, 1, 1]))
    ref = ImageVolume(a.astype(np.uint8), spatial, "label")
    q = pair._disagreement(ref, ref.with_data(b.astype(np.uint8)), ref)
    assert q["disagree_volume_mm3"] == 24
    assert q["disagree_bbox_voxel_centers_lps_mm"] == [[4, 29, 38], [4, 29, 38]]
