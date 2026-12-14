import json
import numpy as np
import pytest

from eonmedimage.vascular.cpr_preview import read_cpr, preview_rgb, pixel_info
from test_cpr import phantom,run
from eonmedimage.vascular.paths import VesselPath


def archive(tmp_path):
    image,_,overlay=phantom()
    path=VesselPath(image.spatial.world([[0,12,4],[0,12,12]]))
    data=run(image,path,overlay=overlay,angles_deg=[0])
    meta={'schema':'eonmedimage.curved-reformat','version':1,'coordinate_system':'LPS','units':'mm',
          'axis_order':['view','station','offset'],'affine_image':False,'shape':list(data['valid'].shape),
          'valid_pixels':int(data['valid'].sum()),'overlay_supplied':True}
    file=tmp_path/'cpr.npz'
    np.savez_compressed(file,metadata=json.dumps(meta),**data)
    return file,meta,data


def test_preview_validity_and_readback(tmp_path):
    p,meta,data=archive(tmp_path)
    m,d=read_cpr(p)
    assert m==meta
    for k in d: np.testing.assert_array_equal(d[k],data[k])
    rgb=preview_rgb(d,0,-100,100)
    assert rgb.dtype==np.uint8
    np.testing.assert_array_equal(rgb[~d['valid'][0]],np.tile([90,28,68],(np.count_nonzero(~d['valid'][0]),1)))
    assert pixel_info(d,0,0,0)['valid'] is False
    assert pixel_info(d,0,0,0)['intensity'] is None
    assert pixel_info(d,0,0,len(d['offset_mm'])//2)['valid'] is True


def test_exact_overlay_label():
    image,path,overlay=phantom()
    data=run(image,path,overlay=overlay)
    a=preview_rgb(data,0,-100,100)
    b=preview_rgb(data,0,-100,100,label_id=2**63+7)
    selected=data['valid'][0]&(data['overlay'][0]==2**63+7)
    assert selected.any()
    np.testing.assert_array_equal(a[~selected],b[~selected])
    assert np.all(np.any(a[selected]!=b[selected],axis=1))
    s,t=np.argwhere(selected)[0]
    assert pixel_info(data,0,int(s),int(t))['label']==str(2**63+7)


@pytest.mark.parametrize('fault',['valid','axis','frame','metadata','extra','vertex'])
def test_reject_bad_archive(tmp_path,fault):
    p,meta,data=archive(tmp_path)
    if fault=='valid': data['intensity'][~data['valid']]=0
    elif fault=='axis': data['arc_length_mm'][1]=0
    elif fault=='frame': data['u_lps'][0]=0
    elif fault=='metadata': meta['valid_pixels']+=1
    elif fault=='vertex': data['source_vertex_index'][-1]=2**60
    else: data['unexpected']=np.zeros(1)
    np.savez_compressed(p,metadata=json.dumps(meta),**data)
    with pytest.raises(ValueError): read_cpr(p)


def test_bad_window():
    image,path,_=phantom()
    with pytest.raises(ValueError): preview_rgb(run(image,path),0,1,1)


def test_large_finite_window():
    image,path,_=phantom()
    rgb=preview_rgb(run(image,path),0,-1e306,1e306)
    assert np.all(rgb==128)
