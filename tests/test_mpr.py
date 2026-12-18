"""Manufactured physical-coordinate MPR and exact-label tests."""
import json
import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.mpr import reformat, rotation_basis, pixel_info, preview_rgb, reformat_spec


def phantom():
    d=rotation_basis([23,-17,9]) @ np.diag([-1.,1.,1.])
    s=Spatial([10,-5,30],[.8,1.3,2.1],d)
    idx=np.moveaxis(np.indices((17,18,19)),0,-1)
    p=s.world(idx)
    # A world-linear intensity field must be reproduced by trilinear MPR.
    image=ImageVolume(2*p[...,0]-3*p[...,1]+.5*p[...,2]+7,s)
    labels=ImageVolume(np.full(image.shape,2**63+7,dtype=np.uint64),s,"label")
    return image,labels,s.world([8,8,9])


@pytest.mark.parametrize("mode,views",[("orthogonal",3),("plane",1)])
def test_rotated_reflected_anisotropic_world_linear(mode,views):
    image,labels,center=phantom()
    data=reformat(image,center,half_width_mm=2,pixel_step_mm=.5,
                  basis_lps=rotation_basis([31,11,-16]),mode=mode,overlay=labels)
    assert data["valid"].shape==(views,9,9) and data["valid"].all()
    assert data["overlay"].dtype==np.uint64 and np.all(data["overlay"]==np.uint64(2**63+7))
    assert len(data["view_names"])==views
    for k,a in enumerate(data["pixel_to_lps"]):
        assert np.linalg.det(a[:3,:3])==pytest.approx(.25)
        for row,col in [(0,0),(4,4),(2,6),(8,8)]:
            p=(a @ [col,row,0.,1.])[:3]
            expected=2*p[0]-3*p[1]+.5*p[2]+7
            assert data["intensity"][k,row,col]==pytest.approx(expected,abs=1e-10)
            info=pixel_info(data,k,row,col)
            np.testing.assert_allclose(info["lps_mm"],p)
            assert info["label"]==str(2**63+7)
        np.testing.assert_allclose(pixel_info(data,k,4,4)["lps_mm"],center)


def test_outside_fov_and_nearest_exact_labels():
    idx=np.indices((4,4,4))
    image=ImageVolume(idx[0].astype(float))
    label=ImageVolume((idx[0]+100*idx[1]).astype(np.uint64),kind="label")
    data=reformat(image,[.6,.6,0],half_width_mm=1,pixel_step_mm=1,mode="plane",overlay=label)
    assert data["valid"][0].sum()==4
    assert np.isnan(data["intensity"][0,0,0])
    assert pixel_info(data,0,0,0)["intensity"] is None
    assert pixel_info(data,0,1,1)["label"]=="101"
    assert pixel_info(data,0,1,1)["intensity"]==pytest.approx(.6)
    rgb=preview_rgb(data,0,0,3,label_id=101,crosshair=False)
    assert rgb.shape==(3,3,3)
    np.testing.assert_array_equal(rgb[0,0],[90,28,68])
    assert rgb[1,1,2]>rgb[1,1,0]
    assert not data["overlay"][~data["valid"]].any()


@pytest.mark.parametrize("offset,expected", [
    (-1e-7, 4), (-1e-13, 5), (0., 5), (1e-13, 5), (1e-7, 5),
])
def test_tilted_half_voxel_labels_and_linear_intensity(offset, expected):
    basis = rotation_basis([23, -17, 9])
    grid = Spatial([12, -5, 30], [.8, 1.3, 2.1], basis)
    z = np.broadcast_to(np.arange(9), (17, 13, 9))
    image = ImageVolume(z.astype(float), grid)
    labels = image.with_data(z.astype(np.uint64) + np.uint64(2**63), "label")
    data = reformat(image, grid.world([8, 6, 4.5+offset]), half_width_mm=3.,
                    pixel_step_mm=.4, basis_lps=basis, mode="plane", overlay=labels)
    assert data["valid"].all()
    assert np.all(data["overlay"] == np.uint64(2**63 + expected))
    np.testing.assert_allclose(data["intensity"], 4.5+offset, atol=5e-14, rtol=0)


def test_overlay_upper_corner_clipped_only_within_tolerance():
    image = ImageVolume(np.ones((5, 4, 1)))
    labels = image.with_data(np.arange(20, dtype=np.uint64).reshape(image.shape), "label")
    for delta, valid in ((1e-14, True), (1e-7, False)):
        data = reformat(image, [4+delta, 3+delta, 0], half_width_mm=1, pixel_step_mm=1,
                        mode="plane", overlay=labels)
        assert bool(data["valid"][0, 1, 1]) is valid
        assert data["overlay"][0, 1, 1] == (19 if valid else 0)


def test_singleton_axis_and_fully_invalid():
    image=ImageVolume(np.ones((1,3,3)))
    data=reformat(image,[0,1,1],half_width_mm=1,pixel_step_mm=1)
    assert data["valid"].sum(axis=(1,2)).tolist()==[3,3,9]
    out=reformat(image,[100,100,100],half_width_mm=1,pixel_step_mm=1)
    assert not out["valid"].any() and np.isnan(out["intensity"]).all()


@pytest.mark.parametrize("kwargs",[
    {"half_width_mm":0}, {"pixel_step_mm":True}, {"pixel_step_mm":1e-9},
    {"basis_lps":np.diag([-1,1,1])}, {"basis_lps":np.ones((3,3))},
    {"mode":"unknown"}, {"half_width_mm":np.nan},
    {"overlay":ImageVolume(np.zeros((17,18,19),dtype=np.uint8),kind="label")},
])
def test_invalid_inputs(kwargs):
    image,_,center=phantom()
    params=dict(half_width_mm=2,pixel_step_mm=.5)
    params.update(kwargs)
    with pytest.raises(ValueError):
        reformat(image,center,**params)


def test_bad_indices_window_and_angles():
    image,_,center=phantom()
    data=reformat(image,center,half_width_mm=1,pixel_step_mm=1)
    for idx in [(True,1,1),(0,-1,0),(0,1,3)]:
        with pytest.raises(ValueError): pixel_info(data,*idx)
    with pytest.raises(ValueError): preview_rgb(data,0,2,1)
    with pytest.raises(ValueError): preview_rgb(data,0,0,1,label_id=1)
    with pytest.raises(ValueError): rotation_basis([0,0,np.nan])


def test_cli_archive_and_no_overwrite(tmp_path):
    from eonmedimage.cli import main
    from eonmedimage.workbench import command
    image,labels,center=phantom()
    write_volume(image,tmp_path/"image.npz")
    write_volume(labels,tmp_path/"labels.npz")
    spec=tmp_path/"spec.json"
    out=tmp_path/"mpr.npz"
    body=dict(image="image.npz",overlay="labels.npz",coordinate_system="LPS",units="mm",
              center_lps_mm=center.tolist(),half_width_mm=2,pixel_step_mm=.5,reviewed=True)
    spec.write_text(json.dumps(body),encoding="utf-8")
    args=command("Multiplanar reformat (MPR)",[str(spec),str(out)])
    assert args[1:4]==["-m","eonmedimage","mpr"]
    assert main(args[3:])==0
    with np.load(out,allow_pickle=False) as z:
        m=json.loads(z["metadata"].item())
        assert m["shape"]==[3,9,9] and m["valid_pixels"]==243
        assert z["overlay"].dtype==np.uint64
        assert m["clinical_validation"] is False
    before=out.read_bytes()
    assert main(args[3:])==2 and out.read_bytes()==before
    body["reviewed"]=False
    spec.write_text(json.dumps(body),encoding="utf-8")
    with pytest.raises(ValueError):
        reformat_spec(spec,tmp_path/"denied.npz")
    assert not (tmp_path/"denied.npz").exists()


def test_float16_intensity_and_exact_out_of_range_label():
    image=ImageVolume(np.full((3,3,3),1.5,dtype=np.float16))
    labels=ImageVolume(np.full((3,3,3),2**63-1,dtype=np.int64),kind="label")
    data=reformat(image,[1,1,1],half_width_mm=1,pixel_step_mm=1,overlay=labels)
    assert np.all(data["intensity"]==1.5)
    plain=preview_rgb(data,0,0,2,crosshair=False)
    np.testing.assert_array_equal(preview_rgb(data,0,0,2,label_id=2**63,crosshair=False),plain)
    assert not np.array_equal(preview_rgb(data,0,0,2,label_id=2**63-1,crosshair=False),plain)


def test_large_finite_window_without_intermediate_overflow():
    image=ImageVolume(np.full((3,3,3),1e307))
    data=reformat(image,[1,1,1],half_width_mm=1,pixel_step_mm=1,mode="plane")
    rgb=preview_rgb(data,0,0,2e307,crosshair=False)
    assert np.all(rgb==128)
