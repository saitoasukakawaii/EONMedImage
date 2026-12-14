import json
import math

import numpy as np
import pytest

from eonmedimage.core.image import Spatial, ImageVolume
from eonmedimage.io.volume import write_volume
from eonmedimage.vascular.paths import VesselPath
from eonmedimage.vascular.cpr import curved_reformat, pixel_lps, reformat_spec, stations


def phantom(direction=np.eye(3)):
    sp = Spatial([11,-7,3],[.5,.8,1.2],direction)
    idx = np.moveaxis(np.indices((31,25,21)) ,0,-1)
    xyz = sp.world(idx)
    image = ImageVolume(xyz @ np.array([2.,-3.,.7])+10,sp)
    labels = np.zeros(image.shape,np.uint64)
    labels[15:,:,:] = 2**63+7
    path = VesselPath(sp.world([[15,12,3],[15,12,8],[18,12,12],[18,12,17]]))
    return image,path,ImageVolume(labels,sp,'label')


def run(image,path,**kwargs):
    return curved_reformat(image,path,**{'half_width_mm':2.,'sample_step_mm':.5,
                                       'station_step_mm':1.1,**kwargs})


@pytest.mark.parametrize('direction',[np.eye(3),np.array([[0,1,0],[1,0,0],[0,0,1]]),
    np.array([[math.cos(.43),0,math.sin(.43)],[0,-1,0],[-math.sin(.43),0,math.cos(.43)]])])
def test_curved_affine_ramp_exact_and_labels(direction):
    image,path,overlay=phantom(direction)
    out=run(image,path,overlay=overlay,angles_deg=[0,37,90])
    assert out['valid'].all()
    assert out['overlay'].dtype==np.uint64
    for a,s,t in np.ndindex(out['valid'].shape):
        world=pixel_lps(out,a,s,t)
        assert out['intensity'][a,s,t]==pytest.approx(world @ [2.,-3.,.7]+10,abs=1e-10)
        ijk=np.floor(image.spatial.index(world)+.5).astype(int)
        # Exact half-voxel ties are numerically ambiguous; skip those axes.
        if abs((image.spatial.index(world)[0]%1)-.5)>1e-10:
            assert out['overlay'][a,s,t]==overlay.data[tuple(ijk)]
    original=out['source_vertex_index']>=0
    np.testing.assert_array_equal(out['origins_lps_mm'][original],path.points)
    np.testing.assert_array_equal(out['arc_length_mm'][original],path.arc_length)
    assert np.max(np.diff(out['arc_length_mm']))<=1.1+1e-12
    assert out['intensity'].shape[0]==3


def test_partial_support_not_background():
    image,_,overlay=phantom()
    path=VesselPath(image.spatial.world([[0,12,4],[0,12,12]]))
    out=run(image,path,overlay=overlay,angles_deg=[0])
    assert out['valid'].any() and not out['valid'].all()
    assert np.isnan(out['intensity'][~out['valid']]).all()
    assert (out['overlay'][~out['valid']]==0).all()
    assert np.isfinite(out['intensity'][out['valid']]).all()
    with pytest.raises(ValueError): pixel_lps(out,0,-1,0)


def test_zero_intensity_valid():
    image,path,_=phantom()
    out=run(image.with_data(np.zeros(image.shape)),path)
    assert np.all(out['intensity'][out['valid']]==0)
    assert 'overlay' not in out


@pytest.mark.parametrize('options',[{'angles_deg':[]},{'angles_deg':[0,0]}, {'angles_deg':[180]},
    {'angles_deg':[float('nan')]},{'station_step_mm':1e-8},{'station_step_mm':True},
    {'sample_step_mm':1e-10},{'half_width_mm':-1}])
def test_invalid_options(options):
    image,path,_=phantom()
    with pytest.raises(ValueError): run(image,path,**options)


def test_unaligned_overlay_and_reversal():
    image,path,overlay=phantom()
    with pytest.raises(ValueError,match='aligned'):
        run(image,path,overlay=ImageVolume(overlay.data,Spatial(),'label'))
    with pytest.raises(ValueError,match='reverses'):
        run(image,VesselPath([path.points[0],path.points[1],path.points[0]]))


def test_station_exact_vertices():
    p=VesselPath([[0,0,0],[0,0,1],[1,0,1]])
    pp,s,ids=stations(p,.6)
    np.testing.assert_allclose(s,[0,.5,1,1.5,2])
    np.testing.assert_array_equal(pp.points[ids>=0],p.points)


def test_local_spec(tmp_path):
    image,path,overlay=phantom()
    write_volume(image,tmp_path/'image.npz'); write_volume(overlay,tmp_path/'label.npz')
    (tmp_path/'paths.json').write_text(json.dumps({'coordinate_system':'LPS','units':'mm','paths':[{'points':path.points.tolist()}]}))
    spec=tmp_path/'spec.json'; out=tmp_path/'cpr.npz'
    cfg={'image':'image.npz','overlay':'label.npz','paths':'paths.json','path_index':0,'half_width_mm':2,
         'sample_step_mm':.5,'station_step_mm':1.,'angles_deg':[0,90],'reviewed':True}
    spec.write_text(json.dumps(cfg))
    meta=reformat_spec(spec,out)
    with np.load(out,allow_pickle=False) as data:
        assert json.loads(data['metadata'].item())==meta
        assert meta['shape']==list(data['intensity'].shape)
        assert data['overlay'].dtype==np.uint64
    with pytest.raises(ValueError,match='new NPZ'): reformat_spec(spec,out)
    cfg['reviewed']=False;spec.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='reviewed'): reformat_spec(spec,tmp_path/'bad.npz')
