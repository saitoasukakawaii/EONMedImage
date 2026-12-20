"""Cross-backend tests against Python/SciPy, independent of dispatch defaults."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from eonmedimage import backend, mpr, slab, ImageVolume, Spatial
from eonmedimage.vascular import cpr, paths, track_quality
from scipy.ndimage import map_coordinates


def test_backend_selection(monkeypatch):
    def absent(name):
        raise ModuleNotFoundError(name=name)
    monkeypatch.setattr(backend, "import_module", absent)
    assert backend._load("python") is None and backend._load("auto") is None
    with pytest.raises(ImportError, match="requested"):
        backend._load("cpp")
    with pytest.raises(ValueError):
        backend._load("wrong")
    for version in (3, 4, 5, 6, 99):
        monkeypatch.setattr(backend,"import_module",lambda _:SimpleNamespace(api_version=version))
        for mode in ("auto", "cpp"):
            with pytest.raises(ImportError,match="Incompatible.*API 7"):
                backend._load(mode)


@pytest.fixture
def cpp():
    return pytest.importorskip("_eonmed_native")


@pytest.mark.parametrize("dtype",[np.float64,np.float32,np.int16,np.uint16,np.uint8,np.int32])
def test_sample_parity(cpp,dtype):
    rng=np.random.default_rng(123)
    a=rng.integers(0,250,size=(13,17,1)).astype(dtype)
    points=rng.random((500,3))*[12,16,0]
    expected=map_coordinates(a,points.T,order=1,output=float,mode="nearest")
    np.testing.assert_allclose(cpp.linear(a,points),expected,rtol=1e-12,atol=1e-12)
    with pytest.raises((ValueError,IndexError)):
        cpp.linear(a,[[0,0,1]])


@pytest.mark.parametrize("overlay",[False,True])
@pytest.mark.parametrize("projection", ["single", "mip", "minip", "mean"])
def test_reformat_parity(cpp,overlay,projection):
    grid=Spatial([20,-30,100],[.5,1.25,2],mpr.rotation_basis([23,-37,8])@np.diag([-1.,1.,1.]))
    a=ImageVolume(np.random.default_rng(2).normal(size=(29,23,21)),grid)
    labels=a.with_data((a.data>0).astype(np.uint64)+np.uint64(2**63+23),"label") if overlay else None
    path=paths.VesselPath(grid.world([[3,3,5],[13,15,11],[18,19,15]]))
    options = {} if projection == "single" else dict(
        projection=projection, slab_thickness_mm=6.5, slab_step_mm=.5)
    def run(impl):
        # Deliberately split through an output row in the native run.
        with (patch.object(paths,"native",impl), patch.object(slab, "native", impl),
              patch.object(slab, "_TILE_SAMPLES", 4096 if impl else slab._TILE_SAMPLES)):
            return (mpr.reformat(a,path.points[0],half_width_mm=9,pixel_step_mm=.25,
                                 basis_lps=mpr.rotation_basis([13,2,31]),overlay=labels,**options),
                    cpr.curved_reformat(a,path,half_width_mm=9,sample_step_mm=.25,
                                         station_step_mm=.5,overlay=labels,**options))
    for ref,actual in zip(run(None),run(cpp)):
        for key in ref:
            if ref[key].dtype.kind=="f":
                np.testing.assert_allclose(ref[key],actual[key],rtol=1e-11,atol=1e-11,equal_nan=True)
            else:
                np.testing.assert_array_equal(ref[key],actual[key])


def test_contact_and_order(cpp):
    rng=np.random.default_rng(33)
    a,b=rng.normal(size=(2,1000,3,3))
    a[:300,:,2]=b[:300,:,2]=0
    b[300:400,2]=b[300:400,1]
    with patch.object(track_quality,"native",None):
        expected=track_quality._sat(a,b)
    np.testing.assert_array_equal(cpp.sat(a,b,1e-7),expected)
    boxes=rng.random((200,3))
    keep=(np.abs(boxes[:,None]-boxes[None,:])<=.25).all(axis=2)
    pairs=cpp.pairs(boxes,boxes+.25,boxes,boxes+.25,True,300000)
    np.testing.assert_array_equal(pairs,np.argwhere(np.triu(keep,1)))
    with pytest.raises(ValueError,match="Shorten"):
        cpp.pairs(boxes,boxes+.25,boxes,boxes+.25,True,1)


@pytest.mark.parametrize("dtype", [np.int16, np.int32])
def test_strided_slab_and_inspector_on_imported_zyx_buffer(cpp, dtype):
    grid = Spatial([10, -4, 8], [.6, 1.1, 2.3], mpr.rotation_basis([13, 17, -5]))
    image = ImageVolume(np.arange(9*11*15, dtype=dtype).reshape(9, 11, 15).T, grid)
    assert image.data.flags.f_contiguous
    overlay = image.with_data(image.data.astype(np.uint64) + np.uint64(2**63), "label")
    def run(impl):
        with patch.object(slab, "native", impl):
            if impl:
                sampler = slab._Sampler(image, single_ray=True)
                assert np.shares_memory(sampler.data, image.data)
            data = mpr.reformat(image, grid.world([10, 4, 3]), half_width_mm=2,
                                pixel_step_mm=.5, projection="mip", slab_thickness_mm=4,
                                slab_step_mm=.5, overlay=overlay)
            return data, mpr.depth_profile(image, data, 0, 4, 4)
    ref, expected = run(None)
    actual, trace = run(cpp)
    np.testing.assert_allclose(trace, expected)
    for key in ("valid", "overlay", "peak_offset_mm"):
        np.testing.assert_array_equal(actual[key], ref[key])
    np.testing.assert_allclose(actual["intensity"], ref["intensity"], equal_nan=True)


def test_bad_native_buffers(cpp):
    with pytest.raises(ValueError):
        cpp.stroke([2**31,2**31,8],[0]*3,np.eye(3),[0]*3,1.)
    with pytest.raises(ValueError):
        cpp.sat(np.ones((2,2,3)),np.ones((2,3,3)),1e-7)
    with pytest.raises(ValueError):
        cpp.stitch(-1,32)
    with pytest.raises(ValueError):
        cpp.linear(np.ones((2,2,3)),[[np.nan,0,0]])


def test_vtk_round_trip_candidates(cpp):
    pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from eonmedimage.reconstruction import Surface, from_vtk, to_vtk
    surface=Surface([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],np.array([[0,1,2],[0,1,3]]))
    copy=from_vtk(to_vtk(surface))
    with patch.object(track_quality,"native",None):
        ref=track_quality.contacts(surface,copy)
    with patch.object(track_quality,"native",cpp):
        assert track_quality.contacts(surface,copy)==ref


def test_simpleitk_round_trip(cpp,tmp_path):
    pytest.importorskip("SimpleITK")
    from eonmedimage.io.volume import read_volume, write_volume
    grid=Spatial([2,5,9],[.6,.7,2],np.diag([-1,1,1]))
    image=ImageVolume(np.arange(9*11*13,dtype=np.int16).reshape(9,11,13),grid)
    path=tmp_path/"sample.mha"
    write_volume(image,path)
    loaded=read_volume(path)
    assert grid.same(loaded.spatial)
    def run(src,impl):
        with patch.object(slab,"native",impl):
            return mpr.reformat(src,grid.world([4,5,6]),half_width_mm=3,pixel_step_mm=.25)
    ref,actual=run(image,None),run(loaded,cpp)
    np.testing.assert_array_equal(actual["valid"],ref["valid"])
    np.testing.assert_allclose(actual["intensity"],ref["intensity"],equal_nan=True)
