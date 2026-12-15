import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from eonmedimage.io.surface_exchange import FACET
from eonmedimage.io.track_exchange import prepare
from eonmedimage.reconstruction import Surface
from eonmedimage.vascular import track_quality as tq
from eonmedimage.vascular.section_explorer import Explorer
from eonmedimage.vascular.section_track import SectionTrack
from test_section_explorer import spec


def tri(points):
    return Surface(points, np.array([[0,1,2]]))


BASE = [[0,0,0],[2,0,0],[0,2,0]]


@pytest.mark.parametrize("points,hit", [
    ([[.2,.2,0],[.5,.2,0],[.2,.5,0]], True),
    ([[1.5,1.5,0],[2,1.5,0],[2,2,0]], False),
    ([[1,1,0],[2,1,0],[2,2,0]], True),
    ([[.3,.3,-1],[.3,.3,1],[.6,.3,1]], True),
    ([[1.8,1.8,-1],[1.8,1.8,1],[2,1.8,1]], False),
    ([[0,0,.001],[2,0,.001],[0,2,.001]], False)])
def test_contact_symmetry(points,hit):
    for a,b in [(BASE,points),(points,BASE)]:
        result = tq.contacts(tri(a),tri(b))
        assert result["contact_pairs"]==int(hit)


@pytest.mark.parametrize("extra,face,hit", [
    ([[1,-1,0]],[1,0,3],False),
    ([[1,1,0]],[1,0,3],True),
    ([[1,1,1]],[1,0,3],False),
    ([[-1,0,0],[0,-1,0]],[0,3,4],False),
    ([[.3,.3,-1],[.3,.3,1]],[0,3,4],True),
    ([[.2,.2,0],[.5,.2,0]],[0,3,4],True),
    ([[.3,.3,-1],[.3,.3,1],[.6,.3,1]],[3,4,5],True)])
def test_shared_simplex_and_folds(extra,face,hit):
    mesh = Surface(BASE+extra,np.array([[0,1,2],face]))
    assert tq.contacts(mesh)["first_face_pairs"]==([[0,1]] if hit else [])


@pytest.fixture
def pair(tmp_path):
    view = Explorer(spec(tmp_path))
    return [SectionTrack(view,name,0,2) for name in ("true_lumen","false_lumen")]


def test_export_and_contact_gate(pair,monkeypatch):
    a,b=pair
    data,report=prepare(a,b,["stl"])
    assert report["passed"] and report["active_quality"]["boundary_loops"]==2
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert json.loads(z.read("manifest.json"))==report
        for name,item in report["files"].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==item["sha256"]
        facets=np.frombuffer(z.read("true_lumen.stl"),dtype=FACET,offset=84)
        np.testing.assert_array_equal(facets["vertices"],a.mesh.points.astype("f4")[a.mesh.faces])
    a.edit(0,a.base[0]+[1.5,0])
    data,report=prepare(a,b,["stl"])
    assert data is None and not report["passed"]
    assert report["checks"]["between"]["contact_pairs"]>0
    assert report["overlap_stations"]==[0,1,2]
    with pytest.raises(ValueError,match="opposite"):
        tq.audit(a,a)
    monkeypatch.setattr(tq,"MAX_PAIRS",1)
    with pytest.raises(ValueError,match="Shorten"):
        prepare(a,b,["stl"])


def test_nested_without_triangle_contact(pair):
    a,b=pair
    # Move both towards their shared boundary while preserving source overlap.
    a.edit(0,a.base[0]*.3+[-.4,0])
    b.edit(0,(b.base[0]-[2,0])*1.5+[1,0])
    report=tq.audit(a,b)
    assert not report["passed"] and report["overlap_stations"]==[0,1,2]
    assert not report["checks"]["between"]["contact_pairs"]


def test_vtp_round_trip(pair):
    pytest.importorskip("vtkmodules.vtkIOXML")
    data,report=prepare(pair[1],pair[0],["vtp"])
    assert report["label_id"]==2
    assert "false_lumen.vtp" in zipfile.ZipFile(io.BytesIO(data)).namelist()
