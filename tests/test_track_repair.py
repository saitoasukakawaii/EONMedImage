import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from eonmedimage.io.track_exchange import prepare
from eonmedimage.io.volume import read_volume, write_volume
from eonmedimage.vascular.contours import signed_area
from eonmedimage.vascular.section_explorer import Explorer
from eonmedimage.vascular.section_track import SectionTrack
from eonmedimage.vascular.track_quality import audit
from eonmedimage.vascular.track_repair import repair_track, smooth_station
from test_section_explorer import spec


@pytest.fixture
def pair(tmp_path):
    view = Explorer(spec(tmp_path))
    return [SectionTrack(view,name,0,2) for name in ("true_lumen","false_lumen")]


def test_collision_only_with_both_edits_and_reversible_repair(tmp_path):
    source = spec(tmp_path)
    # Add a two-voxel gap so neither single correction causes contact.
    path = tmp_path/"true_lumen.npz"
    mask = read_volume(path,"mask")
    write_volume(mask.with_data(np.roll(mask.data,-2,axis=0)),tmp_path/"shifted.npz")
    inputs = json.loads(source.read_text())
    inputs["masks"]["true_lumen"] = "shifted.npz"
    source.write_text(json.dumps(inputs))
    view = Explorer(source)
    a,b = [SectionTrack(view,name,0,2) for name in ("true_lumen","false_lumen")]
    a.edit(0,a.base[0]+[.65,0])
    assert audit(a,b)["passed"]
    b.edit(2,b.base[2]-[.65,0])
    assert audit(SectionTrack(view,"true_lumen",0,2),b)["passed"]
    assert not audit(a,b)["passed"]
    assert prepare(a,b,["stl"],paired=True)[0] is None
    before,other = a.export(),b.export()
    fraction = repair_track(a,b)
    assert 0 <= fraction < 1 and audit(a,b)["passed"]
    assert other==b.export()
    a.undo()
    assert before==a.export() and not audit(a,b)["passed"]


def test_no_passing_fraction_is_atomic(pair):
    a,b = pair
    a.edit(1,a.base[1]+[.1,0])
    b.edit(0,b.base[0]-[1.5,0])
    before = a.export()
    with pytest.raises(ValueError, match="No passing"):
        repair_track(a,b)
    with pytest.raises(ValueError, match="contact"):
        smooth_station(a,b,1,.35)
    assert a.export()==before and len(a.history)==1


@pytest.mark.parametrize("j",[0,1,2])
def test_local_smoothing_area_undo_and_pair_exchange(pair,j):
    a,b = pair
    b.edit(0,b.base[0]+[.1,0])
    other = b.export()
    original = a.export()
    smooth_station(a,b,j,.5)
    assert signed_area(a.rings[j])==pytest.approx(signed_area(a.base[j]),abs=1e-10)
    assert not np.allclose(a.rings[j],a.base[j])
    for k in set(range(3))-{j}:
        np.testing.assert_allclose(a.rings[k],a.base[k])
    data,report = prepare(a,b,["stl"],paired=True)
    assert report["passed"] and not report["stl_checks"]["both_rounded"]["contact_pairs"]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert {"true_lumen.stl","false_lumen.stl"} <= set(z.namelist())
        assert json.loads(z.read("opposite.json"))==other
        assert json.loads(z.read("active.json"))==a.export()
        for name,info in report["files"].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==info["sha256"]
    a.undo()
    assert a.export()==original and b.export()==other


def test_reject_bad_requests(pair):
    a,b = pair
    with pytest.raises(ValueError, match="No contact"):
        repair_track(a,b)
    for strength in [0,1.1,np.nan,True]:
        with pytest.raises(ValueError):
            smooth_station(a,b,0,strength)
    assert not a.history
