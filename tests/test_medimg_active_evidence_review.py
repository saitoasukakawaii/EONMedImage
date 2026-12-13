"""Archive and replay mechanics; stand-ins do not qualify native physics."""
import json
from pathlib import Path
import sys
import types

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import active_evidence_review as review


def put(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    inputs = tmp_path / "source"
    inputs.mkdir()
    for name in review.SOURCE_DIRS:
        directory = inputs / name
        directory.mkdir()
        (directory / "fixture.dat").write_bytes(name.encode())
    put(inputs / "fixture.json", {
        "schema": "eonmedimage.synthetic-native-0d1d3d",
        "version": 1, "reviewed": True,
    })
    put(inputs / "crosswalk.json", {})
    results = tmp_path / "run"
    results.mkdir()
    for name in review.RESULT_FILES | {"state_rank0.jsonl"}:
        (results / name).write_text("{}", encoding="utf-8")
    active = {"periodic_qualification": {"converged": False},
              "accepted_complete_cycles": 8}
    torsion = {"rotation_gate_passed": True, "passed": False,
               "max_abs_axial_rotation_rad": 1e-6}
    put(results / "active-receipt.json", active)
    put(results / "torsion-receipt.json", torsion)

    # Stand-ins only verify the archive's independent re-execution mechanism.
    # The actual CLI invokes both real audit functions without substitution.
    calls = []
    def active_audit(source, scratch):
        calls.append("active")
        assert source != inputs
        assert scratch != results
        assert not (scratch / "active-receipt.json").exists()
        put(scratch / "active-receipt.json", active)
    def torsion_audit(source, scratch):
        calls.append("torsion")
        assert review._json(scratch / "active-receipt.json") == active
        put(scratch / "torsion-receipt.json", torsion)

    monkeypatch.setitem(sys.modules, "active_cycle_audit",
                        types.SimpleNamespace(audit=active_audit))
    monkeypatch.setitem(sys.modules, "active_torsion_audit",
                        types.SimpleNamespace(audit=torsion_audit))
    return inputs, results, tmp_path / "archive", calls


def test_snapshot_negative_result_and_external_anchor(evidence):
    inputs, results, dest, calls = evidence
    originals = review._inventory(results)
    report = review.archive(inputs, results, dest)
    assert calls == ["active", "torsion"]
    assert report["raw_replay_verified"] is True
    assert report["passed"] is False
    assert report["externally_anchored"] is False
    assert review._inventory(results) == originals
    archive_before = review._inventory(dest)
    anchored = review.verify(dest, expected_manifest_sha256=report["manifest_sha256"])
    assert anchored["externally_anchored"] is True
    assert review._inventory(dest) == archive_before
    with pytest.raises(ValueError, match="qualification not met"):
        review.verify(dest, require_stable=True)
    with pytest.raises(ValueError, match="external manifest"):
        review.verify(dest, expected_manifest_sha256="0" * 64)
    with pytest.raises(FileExistsError):
        review.archive(inputs, results, dest)


@pytest.mark.parametrize("mode", ["missing", "extra", "mutated"])
def test_inventory_rejects_tampering(evidence, mode):
    inputs, results, dest, _ = evidence
    review.archive(inputs, results, dest)
    path = dest / "inputs" / "mesh" / "fixture.dat"
    if mode == "missing":
        path.unlink()
    elif mode == "extra":
        path.with_name("extra.dat").write_bytes(b"new")
    else:
        path.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        review.verify(dest)


@pytest.mark.parametrize("receipt,key,value,error", [
    ("active-receipt.json", "periodic_qualification", {"converged": True},
     "archived active receipt differs"),
    ("torsion-receipt.json", "passed", True, "archived torsion receipt differs"),
])
def test_rehashed_forged_receipt_fails_raw_replay(evidence, receipt, key, value, error):
    inputs, results, dest, _ = evidence
    review.archive(inputs, results, dest)
    path = dest / "results" / receipt
    changed = review._json(path)
    changed[key] = value
    put(path, changed)
    manifest = review._json(dest / "manifest.json")
    manifest["files"]["results/" + receipt] = review._sha(path)
    put(dest / "manifest.json", manifest)
    with pytest.raises(ValueError, match=error):
        review.verify(dest)


def test_source_link_and_incomplete_evidence_rejected(evidence):
    inputs, results, dest, _ = evidence
    (results / "journal-source.json").unlink()
    with pytest.raises(ValueError, match="missing or unsafe"):
        review.archive(inputs, results, dest)
    assert not dest.exists()
    put(results / "journal-source.json", {})
    link = inputs / "mesh" / "link"
    try:
        link.symlink_to(inputs / "fixture.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="symlink"):
        review.archive(inputs, results, dest)
    assert not dest.exists()


def test_destination_inside_source_rejected(evidence):
    inputs, results, _, _ = evidence
    with pytest.raises(ValueError, match="outside source"):
        review.archive(inputs, results, inputs / "archive")


def test_duplicate_manifest_keys_rejected(evidence):
    inputs, results, dest, _ = evidence
    review.archive(inputs, results, dest)
    (dest / "manifest.json").write_text(
        '{"schema":"a","schema":"b","version":1,"files":{}}',
        encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        review.verify(dest)
