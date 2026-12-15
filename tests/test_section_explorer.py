import json
from pathlib import Path

import numpy as np
import pytest

from eonmedimage.io.volume import write_volume
from eonmedimage.section_panel import chart, scene, section_image
from eonmedimage.vascular.section_explorer import Explorer, outline, series
from eonmedimage.vascular.section_profile import measure_spec
from test_section_profile import phantom


def spec(root, width=8., direction=None):
    masks,path = phantom(direction)
    for name,volume in masks.items():
        write_volume(volume,root/(name+".npz"))
    (root/"path.json").write_text(json.dumps(dict(coordinate_system="LPS",units="mm",
                                                paths=[dict(points=path.points.tolist())])))
    source = root/"spec.json"
    source.write_text(json.dumps(dict(masks={n:n+".npz" for n in masks}, paths="path.json",
        path_index=0,half_width_mm=width,sample_step_mm=.2,reviewed=True)))
    return source


@pytest.mark.parametrize("direction", [None, [[0,1,0],[1,0,0],[0,0,1]]])
def test_same_as_cli_and_independent_pixels(tmp_path,direction):
    path = spec(tmp_path,direction=direction)
    view = Explorer(path)
    assert view.report == measure_spec(path,tmp_path/"result.json")
    for i,row in enumerate(view.report["stations"]):
        plane = view.planes[i]
        assert not plane.flags.writeable
        assert section_image(plane).shape == (81,81,3)
        for code,name in enumerate(view.report["supplied_labels"],1):
            mask = plane == code
            metric = row["measurements"]["labels"][name]
            assert metric["area_mm2"] == pytest.approx(mask.sum()*.04)
            v,u = (np.argwhere(mask).mean(axis=0)-40)*.2
            world = np.array(row["origin_lps_mm"])+u*np.array(row["u_lps"])+v*np.array(row["v_lps"])
            np.testing.assert_allclose(world,metric["centroid_lps_mm"],atol=1e-10)
        points = outline(view.report,i)
        np.testing.assert_allclose(points[:4].mean(axis=0),row["origin_lps_mm"])
        np.testing.assert_allclose((points-view.path.points[i])@row["normal_lps"],0,atol=1e-10)
        assert np.linalg.norm(points[1]-points[0]) == pytest.approx(16.2)


@pytest.mark.parametrize("width,status",[(3.,"roi_edge_contact"),(12.,"outside_image_support")])
def test_invalid_sections(tmp_path,width,status):
    view = Explorer(spec(tmp_path,width))
    assert all(row["status"] == status for row in view.report["stations"])
    assert series(view.report,"true_lumen","area_mm2") == [None]*3
    assert (1 in view.planes) == (width==3.)


def test_proposal_recomputes_neighbors_and_restores(tmp_path):
    source = spec(tmp_path)
    original = {p:p.read_bytes() for p in tmp_path.iterdir()}
    view = Explorer(source)
    first = view.export()
    mesh = view.surfaces()
    view.move(1,.5,0)
    changed = view.export()
    assert changed["status"] == "unreviewed_proposal"
    assert changed["profile"]["stations"][0]["normal_lps"] != first["profile"]["stations"][0]["normal_lps"]
    assert changed["source_points_lps_mm"] == first["current_points_lps_mm"]
    assert mesh is view.surfaces()
    json.dumps(changed,allow_nan=False)
    view.undo()
    assert first == view.export()
    view.move(2,0,.25)
    view.reset()
    assert view.export() == first and not view.history
    assert all(p.read_bytes()==v for p,v in original.items())


@pytest.mark.parametrize("args", [(0,0,0),(1,9,0),(1,float("nan"),0),(-1,1,0),(True,1,0)])
def test_reject_bad_shift_without_mutation(tmp_path,args):
    view = Explorer(spec(tmp_path))
    old = view.export()
    with pytest.raises(ValueError):
        view.move(*args)
    assert view.export() == old and not view.history


def test_plot_linkage(tmp_path):
    pytest.importorskip("plotly")
    view = Explorer(spec(tmp_path))
    fig = scene(view,1,["false_lumen"],.4)
    assert fig.data[0].name=="False Lumen" and len(fig.data)==4
    np.testing.assert_allclose(fig.data[-2].x,outline(view.report,1)[:,0])
    profile = chart(view.report,1,"area_mm2")
    assert profile.layout.shapes[0].x0 == 7.5
    assert all(not t.connectgaps for t in profile.data)


def test_workbench(tmp_path):
    pytest.importorskip("plotly")
    app = pytest.importorskip("streamlit.testing.v1")
    at = app.AppTest.from_file(str(Path(__file__).resolve().parents[1] /
                                   "eonmedimage" / "workbench_app.py"),default_timeout=30).run()
    at.selectbox[0].select("Vessel section explorer").run()
    at.text_input(key="vx_spec").set_value(str(spec(tmp_path)))
    at.checkbox(key="vx_review").check().run()
    at.button(key="vx_load").click().run()
    assert not at.exception and not at.error and len(at.get("plotly_chart"))==2
    at.slider(key="vx_station").set_value(1).run()
    assert at.metric[0].value == "7.50 mm"
    at.number_input(key="vx_du").set_value(.5)
    at.button(key="vx_apply").click().run()
    assert not at.exception and at.metric[0].value != "7.50 mm"
    at.button(key="vx_undo").click().run()
    assert at.metric[0].value == "7.50 mm" and not at.exception
    at.checkbox(key="vx_review").uncheck().run()
    assert not at.get("plotly_chart") and "vessel_explorer" not in at.session_state
