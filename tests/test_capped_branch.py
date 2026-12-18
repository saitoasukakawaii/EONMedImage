"""Structural invariants and fail-closed replay of an oblique branch export."""
import io
import json
from pathlib import Path
from runpy import run_path
import zipfile

import numpy as np
import pytest

from eonmedimage.backend import native
from eonmedimage.cli import main
from eonmedimage.exchange.branch_bundle import build_from_spec
from eonmedimage.exchange.capped_branch import capped_download, export_capped, verify_capped
from eonmedimage.vascular import port_caps


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "branch_capped.json"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    if native is None:
        pytest.importorskip("vtkmodules.vtkFiltersCore")
    demo = tmp_path_factory.mktemp("oblique") / "demo"
    run_path(str(ROOT / "scripts" / "branch_demo.py"))["generate"](demo)
    labels = demo / "branches.npz"
    branch, inlet, _ = build_from_spec(labels, EXAMPLE, capped=True)
    assert inlet == 1 and branch.exact_cuts and not branch.cut_axes
    return labels, branch


def test_retains_rims_and_wall(model):
    _, branch = model
    mesh, ids, reports = port_caps.refined_caps(branch, .7)
    assert not mesh.boundary_loops()
    np.testing.assert_array_equal(mesh.points[:len(branch.wall.points)], branch.wall.points)
    np.testing.assert_array_equal(mesh.faces[ids == 0], branch.wall.faces)
    for port, record in zip(branch.ports, reports, strict=True):
        triangles = mesh.faces[ids == port["id"]]
        old_ids = np.unique(triangles[triangles < len(branch.wall.points)])
        np.testing.assert_array_equal(old_ids, sorted(port["loop"]))
        assert len(triangles) == len(old_ids) + 2*record["added_points"] - 2
        assert record["added_points"] > 0 and record["minimum_mean_ratio"] > 0
        assert record["area_mm2"] == pytest.approx(port["area_mm2"], rel=1e-6)
        points = mesh.points[triangles]
        np.testing.assert_allclose((points-port["origin_lps_mm"]) @ port["outward_lps"], 0, atol=1e-5)
    assert reports[1]["origin_lps_mm"] == [-19., 0., 50.]


def test_closed_download_replay_and_tampering(model, tmp_path, capsys):
    pytest.importorskip("vtkmodules.vtkIOXML")
    labels, branch = model
    archive, report = capped_download(branch, 2, .8, .7, False)
    root = tmp_path / "closed"
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        z.extractall(root)
    recipe = json.loads((root / "eonmesh.json").read_text())
    assert recipe["geometry"]["face_map"] == {"0": 3, "1": 100, "2": 1, "3": 101}
    assert recipe["geometry"]["max_volume"] == .8 and "repair" not in recipe
    assert main(["branch-capped-verify", str(labels), str(root)]) == 0
    assert json.loads(capsys.readouterr().out) == report
    with pytest.raises(FileExistsError):
        export_capped(labels, EXAMPLE, root)
    (root / "extra").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="extra files"):
        verify_capped(labels, root)
    (root / "extra").unlink()
    vtp = root / "geometry" / "lumen.vtp"
    vtp.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="lumen.vtp"):
        verify_capped(labels, root)
    spec = root / "replay.json"
    spec.write_text(json.dumps(dict(json.loads(spec.read_text()), cap_spacing_mm=.6)))
    with pytest.raises(ValueError, match="reviewed settings"):
        verify_capped(labels, root)


@pytest.mark.parametrize("change", [
    {"repair": 1}, {"cap_spacing_mm": True}, {"cap_spacing_mm": 0.},
    {"cap_spacing_mm": float("nan")}, {"exact_cuts": "true"},
])
def test_invalid_settings_rejected(model, tmp_path, change):
    labels, _ = model
    spec = tmp_path / "bad.json"
    spec.write_text(json.dumps(dict(json.loads(EXAMPLE.read_text()), **change)))
    with pytest.raises(ValueError):
        export_capped(labels, spec, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cap_limits_and_missing_rim(monkeypatch):
    rim = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    for spacing, remaining, reason in ((1e-20, 100, "budget"), (20., 100, "No interior"),
                                       (.5, 1, "Combined")):
        with pytest.raises(ValueError, match=reason):
            port_caps._triangulate(rim, spacing, remaining)
    # Simulate a triangulation missing a narrow concavity at the rim.
    from scipy.spatial import Delaunay
    def missing(points):
        triangulation = Delaunay(points)
        triangulation.simplices = triangulation.simplices[1:]
        return triangulation
    monkeypatch.setattr(port_caps, "Delaunay", missing)
    with pytest.raises(ValueError, match="complete rim"):
        port_caps._triangulate(rim, .5, 100)
