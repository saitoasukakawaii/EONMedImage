"""Explicit local runs, quality review and invalidation in the branch editor."""
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace

import pytest

from eonmedimage.branch_study_panel import cell_scene, parse_spacings
from eonmedimage.io.volume import read_volume
from eonmedimage.vascular.path_editor import PathEditor


@pytest.mark.parametrize("text", [
    "", "1", "1, 1.0", "NaN,1", "0,1", "2,-1", "1e999,1", "1,,3", "a,b", "1,2,3,4,5,6,7"
])
def test_study_spacings(text):
    with pytest.raises(ValueError):
        parse_spacings(text)
    assert parse_spacings(".7, 0.8, 9e-1") == [.7, .8, .9]


def _candidate(i, spacing, minimum):
    cells = [
        dict(cell_index=i*10+j, mean_ratio=minimum+.01*j, centroid_lps_mm=[0., j, 16.+i],
             vertices_lps_mm=[[-.25,j-.25,15.75+i],[.75,j-.25,15.75+i],
                              [-.25,j+.75,15.75+i],[-.25,j-.25,16.75+i]], vol_mm3=1/6,
             nearest_port="Source", nearest_port_tag=1, distance_to_port_mm=5.+i)
        for j in range(2)]
    audit = dict(points=2000, tetrahedra=6000, volume_mm3=3443., strict_pass=True,
                 mean_ratio=dict(min=minimum, p05=.44, median=.74), worst_cells=cells,
                 ports=[dict(tag=1, centroid_lps_mm=[0., 0., 11.])])
    return dict(cap_spacing_mm=spacing, status="passed", directory=f"candidate-{i+1:02d}", audit=audit)


def _review(app):
    return next(box for box in app.checkbox if box.key.startswith("branch_study_review_"))


def _downloaded(app):
    return any(b.label=="Download mesh study ZIP" for b in app.get("download_button"))


@pytest.fixture
def study_app(tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    pytest.importorskip("vtkmodules.vtkIOXML")
    test = pytest.importorskip("streamlit.testing.v1")
    demo = tmp_path / "demo"
    script = Path(__file__).resolve().parents[1] / "scripts" / "branch_demo.py"
    run_path(str(script))["generate"](demo)
    editor = PathEditor(read_volume(demo/"branches.npz", "label"), 1)
    editor.set_source([0, 0, 5])
    editor.set_target("Left", [-22, 0, 53])
    editor.set_target("Right", [22, 0, 53])
    editor.extract()
    calls = []

    def run_study(branch, inlet, volume, spacings, repair):
        calls.append((branch.exact_cuts, inlet, volume, spacings, repair))
        if spacings[0] == .2:
            raise RuntimeError("Local mesher unavailable")
        cases = [dict(status="failed", cap_spacing_mm=value, reason="Rim mismatch")
                 for value in spacings]
        if spacings == [.7, .8, .9]:
            cases[0], cases[2] = _candidate(0, .7, .09), _candidate(2, .9, .12)
            return b"archive", dict(candidates=cases, selected_index=2)
        return b"report", dict(candidates=cases, selected_index=None)

    # Only replace the expensive downstream builds. Use real VTP export and UI reruns.
    monkeypatch.setitem(sys.modules, "eonmedimage.exchange.branch_study",
                        SimpleNamespace(study_download=run_study))
    app = test.AppTest.from_string(
        "import streamlit as st\nfrom eonmedimage.branch_panel import render\n"
        "render(st, st.session_state['editor'])", default_timeout=30)
    app.session_state["editor"] = editor
    app.run()
    app.checkbox(key="branch_exact_cuts").check().run()
    app.button[0].click().run()
    app.radio(key="branch_mesh_type").set_value("Closed VTP").run()
    next(c for c in app.checkbox if c.key.startswith("capped_review_")).check().run()
    assert not app.exception and not app.error
    return app, calls


def test_study_is_explicit_and_inspection_does_not_rerun(study_app):
    app, calls = study_app
    assert app.button(key="branch_study_run").disabled
    _review(app).check().run()
    assert not calls and not _downloaded(app)
    app.button(key="branch_study_run").click().run()
    assert not app.exception and not app.error
    assert calls == [(True, 1, 1., [.7, .8, .9], True)]
    assert _downloaded(app)
    data = app.dataframe[-1].value
    assert list(data["Result"]) == ["Passed", "Failed", "Selected"]
    assert data["Reason"].iloc[1] == "Rim mismatch"
    assert app.selectbox[-2].value == 2
    app.selectbox[-2].select(0).run()
    app.selectbox[-1].select(1).run()
    assert not app.exception and len(calls) == 1
    assert "0.000, 1.000, 16.000" in app.caption[-1].value
    assert "0.166667 mm³" in app.caption[-1].value
    branch = app.session_state["branch_ports"][0]
    audit = _candidate(0, .7, .09)["audit"]
    fig = cell_scene(branch, 1, audit, 1)
    assert list(fig.data[-1].marker.size) == [5, 10]
    assert list(fig.data[-4].z) == [16., 11.]
    assert fig.layout.scene.xaxis.title.text == "L (mm)"
    next(c for c in app.checkbox if c.key.startswith("study_detail_")).check().run()
    assert not app.exception and len(calls) == 1
    zoom = cell_scene(branch, 1, audit, 1, detail=True)
    assert zoom.layout.scene.aspectmode == "cube"
    assert list(zoom.layout.scene.zaxis.range) == [15.0625, 16.9375]
    tet = zoom.data[0]
    assert tet.type == "mesh3d" and len(tet.i) == 4
    assert [list(p) for p in zip(tet.x, tet.y, tet.z)] == audit["worst_cells"][1]["vertices_lps_mm"]
    _review(app).uncheck().run()
    _review(app).check().run()
    assert not _downloaded(app) and len(calls) == 1
    app.button(key="branch_study_run").click().run()
    app.checkbox(key="branch_cap_repair").uncheck().run()
    assert not _downloaded(app) and "branch_closed_download" not in app.session_state
    assert "branch_mesh_study" not in app.session_state
    assert len(calls) == 2


def test_rejected_candidates_and_run_failure(study_app):
    app, calls = study_app
    app.text_input(key="branch_study_spacings").set_value("0,1").run()
    assert not calls and not app.button[1:] and app.warning
    app.text_input(key="branch_study_spacings").set_value(".1,.3").run()
    _review(app).check().run()
    app.button(key="branch_study_run").click().run()
    assert _downloaded(app) and "No mesh passed" in app.warning[-1].value
    assert not any(s.label=="Inspect a passing mesh" for s in app.selectbox)
    app.text_input(key="branch_study_spacings").set_value(".2,.3").run()
    assert not _review(app).value and not _downloaded(app)
    _review(app).check().run()
    app.button(key="branch_study_run").click().run()
    assert not app.exception and "Local mesher unavailable" in app.error[-1].value
    assert not _downloaded(app) and len(calls) == 2


def test_single_export_failure_still_allows_a_study(study_app, monkeypatch):
    app, calls = study_app
    def failed_export(*args):
        raise ValueError("Invalid rim for chosen spacing")
    monkeypatch.setattr("eonmedimage.exchange.capped_branch.capped_download", failed_export)
    app.number_input(key="branch_cap_spacing").set_value(.5).run()
    next(c for c in app.checkbox if c.key.startswith("capped_review_")).check().run()
    assert "failed at 0.5 mm" in app.warning[-1].value
    assert not app.get("download_button")
    _review(app).check().run()
    app.button(key="branch_study_run").click().run()
    assert not app.exception and not app.error and len(calls) == 1
    assert [b.label for b in app.get("download_button")] == ["Download mesh study ZIP"]
    app.radio(key="branch_mesh_type").set_value("Open wall").run()
    assert "branch_mesh_study" not in app.session_state
