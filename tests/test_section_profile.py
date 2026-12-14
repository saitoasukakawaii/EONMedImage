import json
import math

import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.vascular.paths import VesselPath
from eonmedimage.vascular.section_profile import section_profile, measure_spec


def phantom(direction=None):
    if direction is None:
        direction = np.eye(3)
    sp = Spatial([15.,-20.,4.], [.5,.75,1.5], direction)
    x,y,z = np.meshgrid(np.arange(41)*.5-10, np.arange(41)*.75-15,
                        np.arange(21)*1.5-15, indexing='ij')
    tl = (x+3.5)**2+y*y <= 2**2
    fl = (x-2)**2+y*y <= 3**2
    thrombus = ((x-2)**2+y*y <= 4**2) & ~fl & ~tl
    masks = {k:ImageVolume(m,sp,'mask') for k,m in zip(('true_lumen','false_lumen','thrombus'),(tl,fl,thrombus))}
    path = VesselPath(sp.world([[20,20,5],[20,20,10],[20,20,15]]))
    return masks,path


def run(masks,path,**kwargs):
    return section_profile(masks,path,**{'half_width_mm':8.,'sample_step_mm':.2,**kwargs})


def test_circle_profile_and_fraction():
    masks,path = phantom()
    out = run(masks,path)
    for row in out['stations']:
        assert row['status']=='ok'
        m = row['measurements']; tl,fl = (m['labels'][k] for k in ('true_lumen','false_lumen'))
        assert tl['area_mm2'] == pytest.approx(math.pi*4, rel=.12)
        assert fl['area_mm2'] == pytest.approx(math.pi*9, rel=.12)
        assert fl['equivalent_diameter_mm'] == pytest.approx(6, rel=.07)
        assert m['true_lumen_fraction_of_labelled_lumina'] == pytest.approx(4/13, abs=.04)
        assert m['labelled_lumen_area_mm2'] == tl['area_mm2']+fl['area_mm2']
        assert m['labels']['flap'] is None
        assert m['labels']['thrombus']['area_mm2'] > 0
    assert [x['arc_length_mm'] for x in out['stations']] == pytest.approx([0,7.5,15])


def test_rotated_reflected_anisotropic_grid():
    theta=.37
    d=np.array([[math.cos(theta),0,math.sin(theta)],[0,-1,0],[-math.sin(theta),0,math.cos(theta)]])
    masks,p=phantom(d)
    rotated=run(masks,p)
    baseline=run(*phantom())
    for a,b in zip(rotated['stations'],baseline['stations']):
        assert a['status']==b['status']=='ok'
        assert a['measurements']['labelled_lumen_area_mm2']==pytest.approx(b['measurements']['labelled_lumen_area_mm2'],rel=.1)
        assert np.dot(a['normal_lps'],d[:,2]) == pytest.approx(1)


def test_roi_truncation_and_fov():
    masks,path=phantom()
    for row in run(masks,path,half_width_mm=3)['stations']:
        assert row['status']=='roi_edge_contact' and row['measurements'] is None
    for row in run(masks,path,half_width_mm=20)['stations']:
        assert row['status']=='outside_image_support' and row['measurements'] is None


def test_zero_is_distinct_from_unsupplied():
    masks,path=phantom()
    masks['false_lumen']=masks['false_lumen'].with_data(np.zeros(masks['false_lumen'].shape,bool))
    masks.pop('thrombus')
    row=run(masks,path)['stations'][1]
    assert row['measurements']['labels']['false_lumen']['area_mm2']==0
    assert row['measurements']['labels']['thrombus'] is None
    assert 'false_lumen_not_sampled' in row['flags']
    assert row['measurements']['true_lumen_fraction_of_labelled_lumina']==1


def test_multiple_components_reported_not_selected():
    masks,path=phantom()
    tl=masks['true_lumen']; data=tl.data.copy(); data[20,13,:]=True
    masks['true_lumen']=tl.with_data(data)
    row=run(masks,path)['stations'][1]
    assert 'true_lumen_multiple_components' in row['flags']
    assert row['measurements']['labels']['true_lumen']['components_4_connected']==2


def test_overlap_and_geometry_rejected():
    masks,path=phantom()
    with pytest.raises(ValueError,match='overlap'):
        run({**masks,'false_lumen':masks['true_lumen']},path)
    bad=ImageVolume(masks['false_lumen'].data,Spatial(), 'mask')
    with pytest.raises(ValueError,match='aligned'):
        run({**masks,'false_lumen':bad},path)


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf'),True,1e-8])
def test_sample_budget(value):
    with pytest.raises(ValueError):
        run(*phantom(),sample_step_mm=value)


def test_spec_output_and_no_overwrite(tmp_path):
    masks,path=phantom()
    for name,vol in masks.items(): write_volume(vol,tmp_path/(name+'.npz'))
    paths=tmp_path/'paths.json'
    paths.write_text(json.dumps({'coordinate_system':'LPS','units':'mm','paths':[{'points':path.points.tolist()}]}))
    spec=tmp_path/'spec.json'; output=tmp_path/'report.json'
    cfg={'masks':{k:k+'.npz' for k in masks},'paths':'paths.json','path_index':0,'half_width_mm':8.,'sample_step_mm':.2,'reviewed':True}
    spec.write_text(json.dumps(cfg))
    report=measure_spec(spec,output)
    assert json.loads(output.read_text())==report
    with pytest.raises(FileExistsError): measure_spec(spec,output)
    cfg['reviewed']=False; spec.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='reviewed'): measure_spec(spec,tmp_path/'bad.json')
    assert not (tmp_path/'bad.json').exists()
