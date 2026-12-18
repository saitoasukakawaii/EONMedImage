"""Linked slab inspection over a manufactured anisotropic depth ramp."""
import json
from pathlib import Path

import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage import workbench


@pytest.fixture
def viewer(tmp_path):
    app = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("plotly.graph_objects")
    z = np.indices((7, 7, 7))[2]
    image = ImageVolume(z.astype(float), Spatial([-2, 4, 8], [1, 1, 2]))
    labels = image.with_data(z.astype(np.uint64) + np.uint64(2**63), "label")
    src, lab = tmp_path / "image.npz", tmp_path / "labels.npz"
    write_volume(image, src)
    write_volume(labels, lab)
    at = app.AppTest.from_file(str(Path(workbench.__file__).with_name("workbench_app.py")),
                               default_timeout=25).run()
    at.selectbox[0].select("Linked MPR viewer").run()
    at.text_input(key="mpr_source").set_value(str(src))
    at.text_input(key="mpr_overlay").set_value(str(lab)).run()
    assert not at.radio
    at.checkbox(key="mpr_reviewed").check().run()
    assert at.radio(key="mpr_projection").value == "single"
    at.number_input(key="mpr_width").set_value(2.)
    at.radio(key="mpr_projection").set_value("mip").run()
    assert not at.error and not at.exception
    return at


@pytest.mark.parametrize("projection,depth,z", [("mip", 2., 4), ("minip", -2., 2)])
def test_jump_links_all_planes_to_off_center_peak(viewer, projection, depth, z):
    at = viewer
    at.radio(key="mpr_projection").set_value(projection)
    at.number_input(key="mpr_slab_thickness").set_value(4.)
    at.number_input(key="mpr_slab_step").set_value(2.)
    at.slider(key="mpr_row_5").set_value(1)
    at.slider(key="mpr_col_5").set_value(3).run()
    assert not at.exception and not at.error
    info = json.loads(at.json[-1].value)
    assert info["projection"] == projection and info["valid_count"] == info["sample_count"] == 3
    assert info["peak_offset_mm"] == depth
    assert info["lps_mm"] == [2., 6., 14.] and info["peak_lps_mm"] == [2., 6., 14. + depth]
    assert info["intensity"] == z and info["label"] == str(2**63 + z)
    assert len(at.get("plotly_chart")) == 1
    at.button(key="mpr_peak_jump").click().run()
    assert not at.exception and not at.error
    assert at.radio(key="mpr_projection").value == "single"
    assert at.slider(key="mpr_row_5").value == at.slider(key="mpr_col_5").value == 2
    assert json.loads(at.json[0].value)["shared_center_lps_mm"] == info["peak_lps_mm"]
    single = json.loads(at.json[-1].value)
    assert single["intensity"] == z and single["label"] == info["label"]
    assert not at.button and not at.get("plotly_chart")


def test_partial_mean_has_no_false_peak_or_label(viewer):
    at = viewer
    at.radio(key="mpr_projection").set_value("mean")
    at.number_input(key="mpr_slab_thickness").set_value(6.)
    at.text_input(key="mpr_center").set_value("1 7 7").run()
    assert not at.exception and not at.error
    info = json.loads(at.json[-1].value)
    assert info["valid"] and not info["center_valid"] and info["label"] is None
    assert info["valid_count"] == 3 and info["sample_count"] == 7
    assert info["intensity"] == pytest.approx(.5)
    assert not at.button and len(at.get("plotly_chart")) == 1
    assert any("partial 25" in entry.value for entry in at.caption)
    at.radio(key="mpr_projection").set_value("mip")
    at.text_input(key="mpr_center").set_value("1 7 -20").run()
    assert not at.exception and not at.error
    assert not json.loads(at.json[-1].value)["valid"]
    assert not at.button and not at.get("plotly_chart")
    at.number_input(key="mpr_slab_step").set_value(0.).run()
    assert not at.exception and "positive" in at.error[0].value
    assert not at.json
