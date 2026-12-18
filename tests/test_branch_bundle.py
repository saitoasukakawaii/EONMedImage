"""Reviewed bifurcations, terminal roles and optional real EONMesh import."""
import io
import json
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from eonmedimage.backend import native
from eonmedimage.cli import main
from eonmedimage.exchange.branch_bundle import downloads, export_branch, export_spec, port_map
from eonmedimage.exchange.bundle import check_bundle
from eonmedimage.io.volume import read_volume, write_volume
from eonmedimage.vascular.branch_ports import BranchPorts
from eonmedimage.vascular.path_editor import PathEditor


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "branch_bundle.json"


@pytest.fixture(scope="module")
def labels(tmp_path_factory):
    root = tmp_path_factory.mktemp("tree") / "demo"
    run_path(str(ROOT / "scripts" / "branch_demo.py"))["generate"](root)
    return root / "branches.npz"


@pytest.fixture(scope="module")
def tree(labels):
    if native is None:
        pytest.importorskip("vtkmodules.vtkFiltersCore")
    editor = PathEditor(read_volume(labels, "label"), 1)
    editor.set_source([0, 0, 5])
    editor.set_target("Left", [-22, 0, 53])
    editor.set_target("Right", [22, 0, 53])
    editor.extract()
    return BranchPorts(editor, 6.)


def test_role_change_and_open_wall(tree, tmp_path):
    mapping = port_map(tree, 2)
    assert [(p["id"], p["name"], p["branch_id"], p["tag"]) for p in mapping] == [
        (1, "Left", 2, 1), (2, "Source", 1, 100), (3, "Right", 3, 101)]
    tree.surface([1, 2, 3])
    root = export_branch(tmp_path / "fluid", tree, 2, max_volume_mm3=.8)
    check_bundle(root)
    ports = json.loads((root / "anatomy.json").read_text())["ports"]
    for item, row in zip(ports, mapping, strict=True):
        port = tree.ports[row["branch_id"] - 1]
        assert item["name"] == port["name"] and item["tag"] == row["tag"]
        np.testing.assert_allclose(item["center_mm"], tree.wall.points[port["loop"]].mean(0), atol=1e-12)
        assert item["area_mm2"] == pytest.approx(port["area_mm2"])
    quality = json.loads((root / "quality.json").read_text())
    assert quality == tree.wall.quality() and quality["signed_volume_mm3"] is None
    geometry = json.loads((root / "eonmesh.json").read_text())["geometry"]
    assert geometry["max_volume"] == .8 and "wall" not in geometry
    assert tree.ports[0]["role"] == "inlet"
    with pytest.raises(FileExistsError):
        export_branch(root, tree, 1)
    assert check_bundle(root)


def test_download_and_cli_replay(tree, labels, tmp_path, capsys):
    archive, spec = downloads(tree, 3, 1.)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert set(z.namelist()) == {"geometry/lumen.obj", "anatomy.json", "spatial.json",
                                    "quality.json", "provenance.json", "eonmesh.json", "manifest.json"}
        z.extractall(tmp_path / "original")
    path = tmp_path / "replay.json"
    path.write_text(spec)
    dest = tmp_path / "replay"
    assert main(["branch-bundle", str(labels), str(path), str(dest)]) == 0
    assert json.loads(capsys.readouterr().out)["ports"] == port_map(tree, 3)
    assert check_bundle(dest) == check_bundle(tmp_path / "original")
    assert str(labels) not in spec
    for change in ({"source_sha256": "0"*64}, {"wall_sha256": "0"*64}, {"inlet": "Left"},
                   {"max_volume_mm3": 2.}, {"cut_axes": {"Left": "-X"}}):
        path.write_text(json.dumps(dict(json.loads(spec), **change)))
        with pytest.raises(ValueError, match="differs"):
            export_spec(labels, path, tmp_path / "wrong")
        assert not (tmp_path / "wrong").exists()
    path.write_text(spec)
    source = read_volume(labels, "label")
    other = tmp_path / "different.npz"
    write_volume(source.with_data(source.data.astype(np.uint16), "label"), other)
    with pytest.raises(ValueError, match="volume differs"):
        export_spec(other, path, tmp_path / "wrong")


def test_explicit_cuts_and_replay(tree, labels, tmp_path):
    editor = PathEditor(read_volume(labels, "label"), 1)
    editor.set_source([0, 0, 5])
    editor.set_target("Left", [-22, 0, 53])
    editor.set_target("Right", [22, 0, 53])
    editor.extract()
    for axes in ({"Missing": "+X"}, {"Right": "X"}, {"Left": "+X"}, {"Source": "-Y"}):
        with pytest.raises(ValueError, match="axis"):
            BranchPorts(editor, 5.75, cut_axes=axes)
    branch = BranchPorts(editor, 5.75, cut_axes={"Left": "-X", "Right": "+X"})
    for p, x in zip(branch.ports[1:], (-19.25, 19.25), strict=True):
        np.testing.assert_allclose(branch.wall.points[p["loop"], 0], x, rtol=0, atol=1e-10)
    archive, replay = downloads(branch, 1, 1.)
    path = tmp_path / "review.json"
    path.write_text(replay)
    export_spec(labels, path, tmp_path / "replay")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert check_bundle(tmp_path / "replay") == json.loads(z.read("manifest.json"))


def test_replay_rejects_changed_reconstruction(tree, labels, tmp_path, monkeypatch):
    _, replay = downloads(tree, 1, 1.)
    path = tmp_path / "review.json"
    path.write_text(replay)
    monkeypatch.setattr("eonmedimage.exchange.branch_bundle._wall_hash", lambda branch: "0"*64)
    with pytest.raises(ValueError, match="wall differs"):
        export_spec(labels, path, tmp_path / "bad-wall")
    assert not (tmp_path / "bad-wall").exists()


@pytest.mark.parametrize("change", [
    {"reviewed": 1}, {"units": "m"}, {"coordinate_system": "RAS"}, {"unexpected": 5},
    {"label": True}, {"max_volume_mm3": True}, {"inset_mm": 0}, {"targets": []},
    {"source_lps_mm": [0, False, 5]}, {"source_sha256": "0"*64}, {"cut_axes": None},
])
def test_invalid_spec_rejected(labels, change, tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(dict(json.loads(EXAMPLE.read_text()), **change)))
    with pytest.raises(ValueError):
        export_spec(labels, path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_invalid_roles(tree, labels, tmp_path):
    for bad in (0, 4, True, 1.):
        with pytest.raises(ValueError, match="inlet"):
            export_branch(tmp_path / "out", tree, bad)
    for bad in (True, 0, np.inf, np.nan):
        with pytest.raises(ValueError, match="volume"):
            export_branch(tmp_path / "out", tree, 1, max_volume_mm3=bad)
    spec = json.loads(EXAMPLE.read_text())
    spec["targets"][0]["name"] = "Source"
    path = tmp_path / "ambiguous.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="reserved"):
        export_spec(labels, path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(os.environ.get("EONMESH_BRANCH") != "1",
                    reason="requires EONMesh medical import, TetGen and libigl")
def test_downstream_medical_build(labels, tmp_path):
    import meshio
    bundle, target = tmp_path / "geometry", tmp_path / "mesh"
    rows = export_spec(labels, EXAMPLE, bundle)
    for args in (("medical-check", bundle), ("medical-build", bundle, "-o", target), ("check", target)):
        r = subprocess.run([sys.executable, "-m", "eonmesh", *map(str, args)],
                           capture_output=True, text=True, timeout=180)
        assert r.returncode == 0, r.stdout + r.stderr
    mesh = meshio.read(target / "fluid.msh")
    assert len(mesh.get_cells_type("tetra")) > 0
    faces = mesh.get_cells_type("triangle")
    tags = mesh.get_cell_data("gmsh:physical", "triangle")
    assert set(tags) == {1, 3, 100, 101}
    ports = json.loads((bundle / "anatomy.json").read_text())["ports"]
    for row, port in zip(rows, ports, strict=True):
        a, b, c = mesh.points[faces[tags == row["tag"]]].transpose(1, 0, 2) * 1000.
        area = np.linalg.norm(np.cross(b-a, c-a), axis=1)/2.
        assert area.sum() == pytest.approx(port["area_mm2"], rel=1e-6)
        # Surface subdivision can shift the vertex mean. Check the branch location in mm.
        center = np.average((a+b+c)/3., axis=0, weights=area)
        assert np.linalg.norm(center - row["center_mm"]) < 2.
