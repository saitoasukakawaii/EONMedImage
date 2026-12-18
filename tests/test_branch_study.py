"""Ranking, failure isolation, and actual EONMesh build and replay."""
import io
import json
import os
from pathlib import Path
from runpy import run_path
import subprocess
from types import SimpleNamespace
import zipfile

import pytest

from eonmedimage.cli import main
from eonmedimage.exchange import branch_study as study
from eonmedimage.exchange.branch_bundle import build_from_spec
from eonmedimage.io.surface_exchange import _json


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "examples" / "branch_capped.json"
integration = pytest.mark.skipif(os.environ.get("EONMESH_BRANCH") != "1",
                                 reason="requires EONMesh with VTK, TetGen and libigl")


def test_ranking_ignores_failures_and_is_independent_of_order():
    def row(h, minimum, p05, count):
        return dict(status="passed", cap_spacing_mm=h,
                    audit=dict(mean_ratio=dict(min=minimum, p05=p05), tetrahedra=count))
    failed = dict(status="failed", cap_spacing_mm=.3)
    assert study._select([failed]) is None
    rows = [failed, row(.9, .1, .5, 120), row(.8, .1, .5, 120),
            row(.7, .1, .5, 130), row(.6, .1, .49, 110), row(.5, .09, .6, 100)]
    for cases in (rows, rows[::-1]):
        assert cases[study._select(cases)]["cap_spacing_mm"] == .8


@pytest.mark.parametrize("values", [None, [.5], [1, 2, 3, 4, 5, 6, 7], [.7, .7],
                                    [True, 1.2], [.6, 0], [.6, -1], [1, float("inf")],
                                    [1, float("nan")], [1, "2"]])
def test_invalid_settings(values):
    with pytest.raises(ValueError):
        study._settings(1., values, True, 30)
    for timeout in (0, 1801, True, 1.5):
        with pytest.raises(ValueError):
            study._settings(1., [.5, .6], True, timeout)


def test_timeout_crash_and_private_diagnostics(tmp_path, monkeypatch):
    def hang(args, **kwargs):
        assert kwargs["timeout"] == 3
        (Path(kwargs["cwd"]) / "diagnostic.face").write_bytes(b"private")
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(ValueError, match="3 s timeout"):
        study._build(tmp_path, 3)
    assert not list(tmp_path.iterdir())
    for stderr, message in ((b"private: inverted tetrahedron at index 8", "inverted tetrahedron"),
                            (b"private: aborted", "exit code")):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr=stderr))
        with pytest.raises(ValueError, match=message) as exc:
            study._build(tmp_path, 3)
        assert "private" not in str(exc.value)


@pytest.fixture
def labels(tmp_path):
    root = tmp_path / "demo"
    run_path(str(ROOT / "scripts" / "branch_demo.py"))["generate"](root)
    return root / "branches.npz"


@integration
def test_measured_ranking_and_replay(labels, tmp_path, capsys):
    dest = tmp_path / "study"
    args = ["branch-study", str(labels), str(SPEC), str(dest), "--spacings-mm", ".7", "20", ".8"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    rows = report["candidates"]
    assert [row["status"] for row in rows] == ["passed", "failed", "passed"]
    assert rows[1]["stage"] == "caps" and not (dest / "candidate-02").exists()
    assert report["selected_directory"] in {"candidate-01", "candidate-03"}
    assert main(["branch-study-verify", str(labels), str(dest)]) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert main(args) == 2  # never overwrite an existing study
    capsys.readouterr()
    for i in (0, 2):
        entry = rows[i]
        root = dest / entry["directory"]
        measured = json.loads((root / "mesh" / "quality.json").read_text())
        assert entry["audit"]["mean_ratio"] == measured["mean_ratio"]
        assert entry["audit"]["strict_pass"] and entry["audit"]["tetrahedra"] > 0
        assert entry["audit"]["worst_cells"][0]["mean_ratio"] == measured["mean_ratio"]["min"]
        assert entry["audit"]["volume_mm3"] == pytest.approx(3443.5)
    best = report["selected_index"]
    assert rows[best]["audit"]["mean_ratio"]["min"] == max(rows[i]["audit"]["mean_ratio"]["min"]
                                                            for i in (0, 2))
    winner = dest / report["selected_directory"]
    assert main(["branch-mesh-check", str(labels), str(winner/"branch"), str(winner/"mesh")]) == 0
    assert json.loads(capsys.readouterr().out) == rows[best]["audit"]
    with pytest.raises(ValueError, match="source"):
        study.check_handoff(labels, dest/"candidate-01"/"branch", dest/"candidate-03"/"mesh")
    # Re-sign a fraudulent winner to exercise independent re-ranking.
    path = dest / "study.json"
    original = path.read_bytes()
    report.pop("study_sha256")
    report["selected_index"] = 2-best
    report["selected_directory"] = rows[2-best]["directory"]
    report["study_sha256"] = study._review_hash(report)
    path.write_bytes(_json(report))
    with pytest.raises(ValueError, match="selection"):
        study.verify_study(labels, dest)
    path.write_bytes(original)
    (dest/"candidate-01"/"mesh"/"fluid.msh").write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        study.verify_study(labels, dest)


@integration
def test_no_surviving_mesh_and_download(labels, tmp_path, capsys):
    dest = tmp_path / "empty"
    assert main(["branch-study", str(labels), str(SPEC), str(dest), "--spacings-mm", "20", "30"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["selected_index"] is report["selected_directory"] is None
    assert {p.name for p in dest.iterdir()} == {"inputs.json", "study.json"}
    assert study.verify_study(labels, dest) == report
    branch, inlet, _ = build_from_spec(labels, SPEC, capped=True)
    data, saved = study.study_download(branch, inlet, 1., [20., 30.], True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert set(z.namelist()) == {"inputs.json", "study.json"}
        assert saved == json.loads(z.read("study.json"))
    (dest/"extra").write_bytes(b"stale")
    with pytest.raises(ValueError, match="inventory"):
        study.verify_study(labels, dest)
