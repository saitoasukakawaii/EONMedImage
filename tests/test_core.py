import numpy as np
import pytest
from eonmedimage.core.image import Spatial, ImageVolume
from eonmedimage.io.volume import read_volume,write_volume
from eonmedimage.preprocessing import crop,resample,resample_to,gaussian,vesselness
from eonmedimage.segmentation import threshold,region_grow,level_set,Segmentation
from eonmedimage.phantoms import tube


def test_spatial_affine_reflection_and_roundtrip():
    sp=Spatial([5,6,7],[.4,1.2,2],[[0,-1,0],[1,0,0],[0,0,-1]])
    p=np.array([[0,1,2],[3,4,5]],float)
    np.testing.assert_allclose(sp.world(p),[[3.8,6,3],[.2,7.2,-3]],atol=1e-12)
    np.testing.assert_allclose(sp.index(sp.world(p)),p,atol=1e-12)
    np.testing.assert_allclose(Spatial.from_dict(sp.to_dict()).affine,sp.affine)
    with pytest.raises(ValueError): Spatial(spacing=[0,1,1])
    with pytest.raises(ValueError): Spatial(direction=[[1,.1,0],[0,1,0],[0,0,1]])
    with pytest.raises(ValueError): sp.origin[0]=1


def test_npz_roundtrip_and_crop(tmp_path):
    v=ImageVolume(np.arange(120).reshape(4,5,6),Spatial([1,2,3],[.5,1,2]))
    write_volume(v,tmp_path/'image.npz'); w=read_volume(tmp_path/'image.npz')
    np.testing.assert_array_equal(v.data,w.data); assert v.spatial.same(w.spatial)
    c=crop(v,[1,2,1],[4,4,5]); assert c.shape==(3,2,4)
    np.testing.assert_allclose(c.spatial.origin,v.spatial.world([1,2,1]))
    np.testing.assert_array_equal(c.data,v.data[1:4,2:4,1:5])


def test_resample_linear_world_field_and_mask():
    sp=Spatial([1,2,3],[2,1,1],[[0,-1,0],[1,0,0],[0,0,1]])
    ijk=np.moveaxis(np.indices((5,5,5)),0,-1); xyz=sp.world(ijk)
    f=lambda x: 3*x[...,0]+2*x[...,1]-x[...,2]
    v=ImageVolume(f(xyz),sp); w=resample(v,[1,.5,.5]); assert w.shape==(9,9,9)
    np.testing.assert_allclose(w.data,f(w.spatial.world(np.moveaxis(np.indices(w.shape),0,-1))),atol=1e-10)
    m=v.with_data(v.data>0,'mask'); r=resample(m,[1,.5,.5]); assert set(np.unique(r.data))<={0,1}
    with pytest.raises(ValueError): resample(m,[1,.5,.5],order=1)
    with pytest.raises(ValueError): resample_to(v,sp,[0,3,4])


def test_gaussian_and_frangi():
    v=ImageVolume(np.ones((9,9,9))*5)
    np.testing.assert_allclose(gaussian(v,1).data,5)
    im,_=tube(shape=(25,25,25),radius_mm=3)
    result=vesselness(im,(.5,1.))
    assert np.isfinite(result.data).all() and result.data.max()>0


def test_threshold_seed_connectivity_and_overlaps():
    a=np.zeros((9,9,9)); a[1:4,1:4,1:4]=10; a[6:8,6:8,6:8]=10
    im=ImageVolume(a); all_mask=threshold(im,9,11); mask=region_grow(im,[[2,2,2]],9,11)
    assert all_mask.data.sum()==35 and mask.data.sum()==27
    with pytest.raises(ValueError): region_grow(im,[[0,0,0]],9,11)
    seg=Segmentation(im); seg.add('a',mask); seg.add('b',all_mask)
    with pytest.raises(ValueError): seg.labels()
    seg2=Segmentation(im); seg2.add('a',mask); seg2.add('b',im.with_data(all_mask.data&~mask.data,'mask'))
    labels,names=seg2.labels(); assert names=={1:'a',2:'b'} and (labels.data==2).sum()==8
    assert seg2.surface('a').quality()['components']==1


def test_level_set_reduces_error_on_sphere():
    xyz=np.moveaxis(np.indices((35,35,35)),0,-1)-17
    r=np.linalg.norm(xyz,axis=-1); truth=r<=10
    im=ImageVolume(np.where(truth,1.,0.)); init=im.with_data(r<=6,'mask')
    result=level_set(im,init,iterations=15,balloon=1,sigma_mm=1.,alpha=100.)
    dice=lambda m:2*np.sum(m&truth)/(np.sum(m)+np.sum(truth))
    assert dice(result.data)>dice(init.data) and dice(result.data)>.85
