import json
import numpy as np
import pytest

from eonmedimage.ai_pipeline import downstream_audit as da
from eonmedimage.ai_pipeline.contracts import ModelSpec
from eonmedimage.ai_pipeline.evidence import write_evidence, review_existing
from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.exchange.bundle import digest, dump_json


def test_regular_tet_and_degenerate():
    p = np.array([[0, 0, 0], [1, 0, 0], [.5, np.sqrt(3)/2, 0],
                  [.5, np.sqrt(3)/6, np.sqrt(2/3)]])*1e-3
    q = da._tet_stats(p, [[0, 1, 2, 3]])
    assert q["minimum_mean_ratio"] == pytest.approx(1.)
    assert q["absolute_volume_m3"] == pytest.approx(np.sqrt(2)/12*1e-9)
    assert q["negative_orientation_cells"] == 0
    assert da._tet_stats(p, [[0, 2, 1, 3]])["negative_orientation_cells"] == 1
    with pytest.raises(ValueError, match="degenerate"):
        da._tet_stats(p, [[0, 1, 2, 2]])


def test_review_link_and_explicit_unsolved_state(tmp_path, monkeypatch):
    # Actual synthetic voxel evidence, edits and dissection reconstruction.
    # Native mesh/solver readers are test doubles in this contract test.
    a = np.zeros((7, 7, 7), np.uint8)
    a[1:3, 1:6, 1:6] = 1
    a[4:6, 1:6, 1:6] = 2
    a[3, 1:6, 1:6] = 3
    a[3, 3, 3] = 4
    source = ImageVolume(a.astype(float), Spatial(spacing=[1., 2., 3.]))
    mapping = {"true_lumen": 1, "false_lumen": 2, "flap": 3, "tear:t": 4}
    spec = ModelSpec("fixture", "synthetic", "1", "a"*64, "CT_BODY", (1, 2, 3, 4))
    entries = []
    for i in range(2):
        folder = tmp_path/str(i)
        folder.mkdir()
        raw = source.with_data(a, "label")
        original = write_evidence(folder/"original", source, raw, spec, configuration={})
        altered = a.copy()
        if i:
            altered[3, 3, 4] = 4
        reviewed = review_existing(original, source.with_data(altered, "label"),
                                   folder/"reviewed", approved=True)
        handoff = folder/"handoff"
        case = handoff/"case"
        (case/"mesh").mkdir(parents=True)
        dump_json(case/"mesh/manifest.json", {"fixture": True})
        dump_json(case/"qualification.json", {"input_spec": {"fixture": True},
                                             "mesh_quality": {"fixture": True}})
        dump_json(case/"case.yaml", {"fixture": True})
        report = json.loads((reviewed/"report.json").read_text())
        dump_json(handoff/"ai_handoff.json", {
            "schema": "eonmedimage.ai.handoff.v1", "scope": "PREPARED_NOT_SOLVED",
            "source_manifest_sha256": digest(reviewed/"manifest.json"),
            "prediction_sha256": report["prediction_sha256"], "model": spec.to_dict(),
            "mapping": mapping, "allow_disconnected_false_lumen": False,
            "downstream_files": {p.relative_to(case).as_posix(): digest(p)
                                 for p in case.rglob("*") if p.is_file()}})
        entries.append({"original": str(original), "reviewed": str(reviewed),
                        "handoff": str(handoff)})
    monkeypatch.setattr(da, "verify_prepared", lambda path: {"fixture": True})
    monkeypatch.setattr(da, "_mesh_stats", lambda path: {"tetrahedra": 1})
    def never(*args, **kwargs):
        raise AssertionError("unsolved pair must not read native histories")
    monkeypatch.setattr(da, "compare_fsi_variants", never)
    gates = {"max_mass_m3_s": 1e-11, "max_inlet_error_m3_s": 1e-11, "max_residual": 1e-7}
    result = da.audit_downstream(*entries, gates=gates)
    assert result["state"] == "GEOMETRY_AND_MESH_CHECKED_NOT_SOLVED"
    assert result["changes"]["anatomy_volume_delta_mm3"]["flap"] == -6.
    assert result["variant"]["review_edits"]["changed_voxels"] == 1
    partial = da.audit_downstream({**entries[0], "execution": "missing"}, entries[1], gates=gates)
    assert partial["state"] == "INCOMPLETE_EXECUTION_PAIR"
    failed = da.audit_downstream(*[{**e, "execution": "missing"} for e in entries], gates=gates)
    assert failed["state"] == "PAIRED_NUMERICAL_AUDIT_FAILED"
    # Even an unchanged byte ledger cannot rescue the wrong source review chain.
    with pytest.raises(ValueError, match="review chain mismatch|edit reconstruction mismatch|handoff evidence binding mismatch"):
        da.audit_downstream({**entries[0], "reviewed": entries[1]["reviewed"]}, entries[1], gates=gates)
