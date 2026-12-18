"""Measured branch acceptance and worst Tet4 locations."""
import hashlib
import json
import os
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from eonmedimage.exchange.branch_audit import _check_source, _port_metrics, _worst_cells, audit_mesh
from eonmedimage.exchange.capped_branch import export_capped
from eonmedimage.io.surface_exchange import _json


def test_measured_patch_uses_area_weighted_centroid_and_checks_each_normal():
    # Unevenly subdivided 2 by 1 mm rectangle in the z=3 plane.
    points = np.array([[0, 0, 3], [.25, 0, 3], [2, 0, 3], [2, 1, 3], [0, 1, 3]])
    triangles = points[[[0, 1, 4], [1, 2, 4], [2, 3, 4]]]
    port = dict(name="A", branch_id=2, tag=100, centroid_lps_mm=[1, .5, 3],
                origin_lps_mm=[.5, .6, 3], outward_lps=[0, 0, 1], area_mm2=2.)
    report = _port_metrics(triangles, port)
    assert report["area_mm2"] == 2. and report["max_plane_error_mm"] == 0.
    np.testing.assert_allclose(report["centroid_lps_mm"], [1, .5, 3])
    assert report["min_normal_cosine"] == 1.
    for change in ({"area_mm2": 3.}, {"origin_lps_mm": [0, 0, 2]},
                   {"centroid_lps_mm": [1.1, .5, 3]}, {"outward_lps": [0, 0, -1]},
                   {"outward_lps": [0, 0, np.nan]}):
        with pytest.raises(ValueError):
            _port_metrics(triangles, dict(port, **change))
    triangles[0] = triangles[0, ::-1]
    with pytest.raises(ValueError, match="Reversed"):
        _port_metrics(triangles, port)


def test_worst_cell_order_and_distance_units():
    points = np.array([[0., 0, 0], [0, 1, 0], [0, 0, 1],
                       [4, 0, 0], [-4, 0, 0], [8, 0, 0]]) / 1000
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [0, 1, 2, 5]])
    ports = [dict(name="A", tag=1, centroid_lps_mm=[-1, .25, .25]),
             dict(name="B", tag=100, centroid_lps_mm=[3, .25, .25])]
    rows = _worst_cells(points, cells, np.array([.6, .1, .1]), ports, 2)
    assert [row["cell_index"] for row in rows] == [1, 2]
    assert [row["nearest_port_tag"] for row in rows] == [1, 100]
    assert [row["distance_to_port_mm"] for row in rows] == pytest.approx([0, 1])
    assert rows[0]["centroid_lps_mm"] == pytest.approx([-1, .25, .25])
    assert [row["vol_mm3"] for row in rows] == pytest.approx([4/6, 8/6])
    np.testing.assert_array_equal(rows[0]["vertices_lps_mm"], points[cells[1]]*1000.)


def test_mismatched_source_recipe_and_tags():
    recipe = dict(units="mm", geometry=dict(path="geometry/lumen.vtp", face_data="ModelFaceID",
                                           face_map={"0": 3, "1": 100, "2": 1}))
    manifest = dict(schema="eonmedimage.capped-branch.v1", coordinate_system="LPS", units="mm",
                    ports=[dict(branch_id=1, tag=100), dict(branch_id=2, tag=1)],
                    sha256={"geometry/lumen.vtp": "a"*64,
                            "eonmesh.json": hashlib.sha256(_json(recipe)).hexdigest()})
    mesh = dict(source_sha256="a"*64)
    assert _check_source(manifest, recipe, mesh, recipe) == {1, 3, 100}
    with pytest.raises(ValueError, match="source"):
        _check_source(manifest, recipe, dict(source_sha256="b"*64), recipe)
    with pytest.raises(ValueError, match="recipe"):
        _check_source(manifest, recipe, mesh, dict(recipe, repair={}))
    manifest["ports"][0]["tag"] = 101
    with pytest.raises(ValueError, match="tags"):
        _check_source(manifest, recipe, mesh, recipe)


@pytest.mark.skipif(os.environ.get("EONMESH_BRANCH") != "1", reason="requires EONMesh with VTK and TetGen")
@pytest.mark.parametrize("repair", [False, True])
def test_oblique_audit_against_actual_cells(tmp_path, repair):
    import meshio
    from eonmesh.bundle import build

    root = Path(__file__).resolve().parents[1]
    demo, branch, target = tmp_path/"demo", tmp_path/"branch", tmp_path/"mesh"
    run_path(str(root/"scripts"/"branch_demo.py"))["generate"](demo)
    spec = json.loads((root/"examples"/"branch_capped.json").read_text(encoding="utf-8"))
    path = tmp_path/"case.json"
    path.write_text(json.dumps(dict(spec, repair=repair)), encoding="utf-8")
    manifest = export_capped(demo/"branches.npz", path, branch)
    recipe = json.loads((branch/"eonmesh.json").read_text(encoding="utf-8"))
    build(branch/"eonmesh.json", target)
    result = audit_mesh(manifest, recipe, target, worst_count=3)
    json.dumps(result, allow_nan=False)
    assert result["strict_pass"] and result["tetrahedra"] > 0
    assert result["volume_mm3"] == pytest.approx(manifest["quality"]["signed_volume_mm3"])
    assert {p["tag"] for p in result["ports"]} == {1, 100, 101}
    assert (result["repair"] is not None) == repair
    if repair:
        assert result["repair"]["after"] == result["mean_ratio"]
    msh = meshio.read(target/"fluid.msh")
    cells = msh.get_cells_type("tetra")
    assert len(result["worst_cells"]) == 3
    assert result["worst_cells"][0]["mean_ratio"] == result["mean_ratio"]["min"]
    for item in result["worst_cells"]:
        vertices = msh.points[cells[item["cell_index"]]] * 1000.
        np.testing.assert_allclose(item["centroid_lps_mm"], vertices.mean(axis=0))
        np.testing.assert_array_equal(item["vertices_lps_mm"], vertices)
        assert item["vol_mm3"] == pytest.approx(np.linalg.det(vertices[1:]-vertices[0])/6, rel=1e-10)
    (target/"extra").write_bytes(b"untracked")
    with pytest.raises(ValueError, match="extra files"):
        audit_mesh(manifest, recipe, target)
    (target/"extra").unlink()
    (target/"fluid.msh").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        audit_mesh(manifest, recipe, target)
