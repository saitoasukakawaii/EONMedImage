import json
from pathlib import Path

import numpy as np
import pytest

from eonmedimage import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.vascular.path_editor import PathEditor
from eonmedimage.vascular.section_profile import measure_spec


def fixture():
    data = np.zeros((13,13,13),np.uint64)
    data[6,6,2:9] = 1
    data[2:11,6,8] = 1
    data[1,1,1] = 1
    data[6,5,5] = 2**63+17
    return ImageVolume(data,Spatial([10,-12,4],[.5,1,2],np.diag([-1,1,1])),"label")


def seeded():
    editor = PathEditor(fixture(),1)
    editor.set_source([7,-6,8])
    editor.set_target("A",[9,-6,20])
    editor.set_target("B",[5,-6,20])
    return editor


def test_shared_trunk_and_native_grid():
    e = seeded()
    r = e.extract()
    assert [p["length_mm"] for p in r["paths"]] == [14,14]
    assert r["unique_length_mm"] == 16
    assert len(r["nodes"])==4 and len(r["segments"])==3
    junction, = [n for n in r["nodes"] if n["child_count"]==2]
    assert junction["point_lps_mm"]==[7,-6,20]
    for p in r["paths"]:
        assert len(p["radii_mm"])==len(p["points"])
        assert all(x>0 for x in p["radii_mm"])
        idx = e.mask.spatial.index(p["points"]).astype(int)
        assert e.mask.data[tuple(idx.T)].all()
    assert json.loads(json.dumps(r,allow_nan=False))==r


def test_interior_target_is_retained():
    e = seeded()
    e.set_target("Mid",[7,-6,12])
    r = e.extract()
    assert len(r["segments"])==4 and r["unique_length_mm"]==16
    assert any(n["target"]=="Mid" and n["child_count"]==1 for n in r["nodes"])


def test_edit_invalidation_undo_and_disconnect():
    e = seeded()
    first = e.extract()
    rev = e.revision
    e.set_target("B",[9.5,-11,6],replace=True)
    assert e.revision!=rev and e.report is None
    with pytest.raises(ValueError, match="disconnected"):
        e.extract()
    assert e.report is None
    e.undo()
    assert e.extract()==first
    e.remove("A")
    assert e.report is None and len(e.extract()["paths"])==1
    e.undo()
    assert e.extract()==first


@pytest.mark.parametrize("name,point",[("A",[7,-6,12]),(" ",[7,-6,12]),("C",[7,-6,8]),
                                      ("C",[9,-6,20]),("C",[7,-7,14]),("C",[np.nan,0,0])])
def test_invalid_seed_is_atomic(name,point):
    e = seeded()
    report = e.extract()
    rev = e.revision
    with pytest.raises(ValueError):
        e.set_target(name,point)
    assert e.report is report and rev==e.revision


def test_large_id_and_missing_endpoints():
    e = PathEditor(fixture(),2**63+17)
    assert int(e.mask.data.sum())==1
    with pytest.raises(ValueError):
        e.extract()


def test_section_consumer(tmp_path):
    e = seeded()
    (tmp_path/"paths.json").write_text(json.dumps(e.extract()))
    write_volume(e.mask,tmp_path/"tl.npz")
    write_volume(e.mask.with_data(np.zeros(e.mask.shape,bool),"mask"),tmp_path/"fl.npz")
    spec = dict(masks={"true_lumen":"tl.npz","false_lumen":"fl.npz"}, paths="paths.json",
                path_index=1,half_width_mm=1.,sample_step_mm=.25,reviewed=True)
    (tmp_path/"spec.json").write_text(json.dumps(spec))
    r = measure_spec(tmp_path/"spec.json",tmp_path/"result.json")
    assert len(r["stations"])==11 and r["stations"][-1]["origin_lps_mm"]==[5,-6,20]


def test_editor_workflow(tmp_path):
    pytest.importorskip("plotly")
    app = pytest.importorskip("streamlit.testing.v1")
    path = tmp_path/"label.npz"
    write_volume(fixture(),path)
    at = app.AppTest.from_file(str(Path(__file__).resolve().parents[1] /
                                   "eonmedimage"/"workbench_app.py"),default_timeout=25).run()
    at.selectbox[0].select("Centerline branch editor").run()
    at.text_input(key="branch_path").set_value(str(path))
    at.checkbox(key="branch_review").check().run()
    at.button(key="branch_load").click().run()
    at.checkbox(key="branch_manual").check().run()
    at.text_input(key="branch_xyz").set_value("7 -6 8").run()
    at.button(key="branch_set").click().run()
    at.text_input(key="branch_xyz").set_value("9 -6 20")
    at.text_input(key="branch_name").set_value("A").run()
    at.button(key="branch_add").click().run()
    at.button(key="branch_extract").click().run()
    assert not at.exception and not at.error and at.metric[2].value=="14.00 mm"
    at.button(key="branch_remove").click().run()
    assert not at.metric and not at.get("download_button")
    at.checkbox(key="branch_review").uncheck().run()
    assert "branch_session" not in at.session_state
