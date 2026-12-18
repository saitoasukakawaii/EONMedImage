"""Build and verify a tagged, pre-capped oblique Y branch with real EONMesh."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from eonmedimage.io.surface_exchange import tagged_surface
from eonmedimage.io.volume import read_volume
from eonmedimage.vascular.branch_ports import BranchPorts
from eonmedimage.vascular.path_editor import PathEditor


ROOT = Path(__file__).resolve().parents[1]
TAGS = {"Source": 1, "Left": 100, "Right": 101}


def _run(module, *args):
    result = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT,
                            text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _patch(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a) / 2
    areas = np.linalg.norm(normals, axis=1)
    centroid = np.average((a + b + c) / 3, axis=0, weights=areas)
    return normals, areas.sum(), centroid


def _check_patch(triangles, reference, port):
    # Triangulation and subdivision may change the unweighted vertex mean.
    normals, area, centroid = _patch(triangles)
    _, expected_area, expected_centroid = _patch(reference)
    n = np.asarray(port["outward_lps"])
    assert np.all(normals @ n > 0)
    np.testing.assert_allclose((triangles - port["origin_lps_mm"]) @ n, 0, atol=1e-5)
    np.testing.assert_allclose(centroid, expected_centroid, rtol=0, atol=1e-5)
    assert area == pytest.approx(expected_area, rel=1e-6)


@pytest.mark.skipif(os.environ.get("EONMESH_BRANCH") != "1",
                    reason="requires EONMesh with VTK, TetGen and libigl")
def test_capped_oblique_branch(tmp_path):
    import meshio
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader

    demo, bundle, target = tmp_path / "demo", tmp_path / "closed", tmp_path / "mesh"
    _run("scripts.branch_demo", demo)
    labels = demo / "branches.npz"
    # Independent original cuts and ear caps, without reading the export recipe.
    editor = PathEditor(read_volume(labels, "label"), 1)
    editor.set_source([0, 0, 5])
    editor.set_target("Left", [-22, 0, 53])
    editor.set_target("Right", [22, 0, 53])
    editor.extract()
    branch = BranchPorts(editor, 6., exact_cuts=True)
    closed, ids = branch.surface(list(branch.caps))
    expected_volume = closed.quality()["signed_volume_mm3"]
    assert {p["name"] for p in branch.ports} == set(TAGS)

    _run("eonmedimage", "branch-capped", labels, ROOT / "examples/branch_capped.json", bundle)
    recipe = bundle / "eonmesh.json"
    cfg = _read(recipe)
    assert cfg["units"] == "mm" and cfg["geometry"]["face_data"] == "ModelFaceID"
    assert cfg["geometry"]["face_map"] == {"0": 3, "1": 1, "2": 100, "3": 101}
    assert set(cfg["repair"]["boundaries"]) == set(TAGS.values())
    assert _read(bundle / "manifest.json")
    vtp = bundle / "geometry/lumen.vtp"
    reader = vtkXMLPolyDataReader()
    reader.SetFileName(str(vtp))
    reader.Update()
    surface, labels, regions = tagged_surface(reader.GetOutput())
    assert not surface.boundary_loops() and np.all(labels == 1)
    assert set(regions) == {0, 1, 2, 3}
    assert surface.quality()["signed_volume_mm3"] == pytest.approx(expected_volume, rel=1e-6)

    _run("eonmesh", "build", recipe, "-o", target)
    _run("eonmesh", "check", target)
    audit = json.loads(_run("eonmesh", "topology", target, "--strict"))
    assert audit["strict_pass"]
    assert _read(target / "manifest.json")["source_sha256"] == hashlib.sha256(vtp.read_bytes()).hexdigest()

    mesh = meshio.read(target / "fluid.msh")
    faces = mesh.get_cells_type("triangle")
    tags = mesh.get_cell_data("gmsh:physical", "triangle")
    assert set(tags) == {1, 3, 100, 101}
    assert set(mesh.get_cell_data("gmsh:physical", "tetra")) == {10}
    for port in branch.ports:
        pid, tag = port["id"], TAGS[port["name"]]
        original = closed.points[closed.faces[ids == pid]]
        _check_patch(surface.points[surface.faces[regions == pid]], original, port)
        _check_patch(mesh.points[faces[tags == tag]] * 1000, original, port)
        assert audit["domains"]["fluid"]["patches"][str(tag)]["components"] == 1
    _, wall_area, _ = _patch(mesh.points[faces[tags == 3]] * 1000)
    assert wall_area == pytest.approx(branch.wall.quality()["area_mm2"], rel=1e-6)

    before = meshio.read(target / "repair_before.vtu")
    np.testing.assert_array_equal(before.get_cells_type("tetra"), mesh.get_cells_type("tetra"))
    np.testing.assert_array_equal(before.get_cells_type("triangle"), faces)
    np.testing.assert_array_equal(before.get_cell_data("BoundaryID", "triangle"), tags)
    boundary = np.unique(faces)
    np.testing.assert_array_equal(before.points[boundary], mesh.points[boundary])
    repair = _read(target / "repair.json")
    assert repair["moved_nodes"] == np.count_nonzero(np.any(before.points != mesh.points, axis=1))
    assert repair["after"]["mean_ratio"]["min"] >= repair["before"]["mean_ratio"]["min"] - 1e-12
    a, b, c, d = mesh.points[mesh.get_cells_type("tetra").T]
    volumes = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6
    assert np.all(volumes > 0)
    assert volumes.sum() * 1e9 == pytest.approx(expected_volume, rel=1e-6)
    for stage in ("before", "after"):
        assert repair[stage]["volume"]["sum"] == pytest.approx(volumes.sum(), rel=1e-9, abs=0)
