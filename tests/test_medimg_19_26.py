import json
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.vascular.dissection import Dissection,Tear
from eonmedimage.vascular.tetmesh import tetrahedralize,smooth_interfaces,boundary_tags,export_tet_reference
from eonmedimage.hemodynamics.unwrap import wrap,unwrap_anchored,corrected_pcmri


def mini(direction=None):
    # Rectangular closed outer shell, two open lumina at z end planes.
    # Two separated one-voxel tear labels; no diagonal fluid/solid ambiguity.
    sp=Spatial(spacing=[.5,.5,.5],direction=np.eye(3) if direction is None else direction)
    x,y,z=np.indices((9,7,9))
    lumen=(x>=1)&(x<=7)&(y>=1)&(y<=5)
    tl=lumen&(x<4); fl=lumen&(x>4); central=lumen&(x==4)
    a=central&(y==3)&(z==2); b=central&(y==3)&(z==6)
    v=lambda m: ImageVolume(m,sp,'mask')
    return Dissection(v(tl),v(fl),v(central&~a&~b),(Tear('a',v(a)),Tear('b',v(b))),v(~lumen))


def rules():
    return [{'axis':2,'corner_index':0,'labels':[1,2],'tag':1},
            {'axis':2,'corner_index':9,'labels':[1],'tag':2},
            {'axis':2,'corner_index':9,'labels':[2],'tag':100},
            {'axis':2,'corner_index':0,'labels':[3,4],'tag':11},
            {'axis':2,'corner_index':9,'labels':[3,4],'tag':12}]


@pytest.mark.parametrize('direction',[np.eye(3),np.diag([-1,1,1]),[[0,-1,0],[1,0,0],[0,0,1]]])
def test_tets_exact_and_smoothing(direction,tmp_path):
    d=mini(direction); m=tetrahedralize(d)
    v,q=m.metrics(); assert len(m.cells)==9*7*9*6
    np.testing.assert_allclose(v,.125/6)
    assert set(m.anatomy())=={1,2,3,4,5}
    assert v.sum()==pytest.approx(9*7*9*.125)
    tags=boundary_tags(m,rules()); assert set(tags)=={1,2,100,11,12,14}
    n,report=smooth_interfaces(m,iterations=3,max_displacement_mm=.1,max_label_volume_change=.1)
    assert report['moved_nodes']>0
    assert report['min_mean_ratio_after']>=.05
    assert report['max_displacement_mm']<=.1
    np.testing.assert_array_equal(n.cells,m.cells)
    np.testing.assert_array_equal(n.labels,m.labels)
    ext=np.unique(m.exterior_faces)
    np.testing.assert_array_equal(n.points[ext],m.points[ext])
    for k,v0 in report['label_volume_mm3_before'].items():
        assert abs(report['label_volume_mm3_after'][k]/v0-1)<=.1+1e-12
    export_tet_reference(n,rules(),tmp_path/'mesh.npz')
    with np.load(tmp_path/'mesh.npz',allow_pickle=False) as f:
        assert f['format']==1 and np.array_equal(f['anatomy'],m.anatomy())
    with pytest.raises(ValueError,match='incomplete'):
        boundary_tags(m,rules()[:-1])
    with pytest.raises(ValueError,match='overlapping'):
        boundary_tags(m,rules()+rules()[:1])


def test_anchored_phase_and_background():
    t,u,v=np.indices((4,6,5))
    true=.4+1.1*t+1.2*u+.2*v
    mask=np.ones(true.shape,bool); mask[:,:,0]=False
    stationary=~mask
    bg=np.array([.3,.4,.5,.6])
    phase=wrap(np.where(mask,true,0)+bg[:,None,None])
    vel,q,got=corrected_pcmri(phase,mask,stationary,{(0,0,1):true[0,0,1]},2.,[1.,2.])
    np.testing.assert_allclose(got,bg,atol=1e-14)
    np.testing.assert_allclose(vel[mask],true[mask]*2/np.pi,atol=1e-12)
    np.testing.assert_allclose(q,(true*mask).sum(axis=(1,2))*4e-6/np.pi)
    with pytest.raises(ValueError,match='unanchored'):
        unwrap_anchored(np.zeros((3,3)),np.eye(3,dtype=bool),{(0,0):0.})
    # Four wrapped edge increments around the loop sum to 2*pi.
    with pytest.raises(ValueError,match='cycle'):
        unwrap_anchored(np.array([[0.,1.6],[-1.6,3.0]]),np.ones((2,2),bool),{(0,0):0.})


def test_dataset_metrics_and_provenance(tmp_path):
    from eonmedimage.io.volume import write_volume
    from eonmedimage.dataset_validation import evaluate
    v=mini().true_lumen
    write_volume(v,tmp_path/'ref.npz'); write_volume(v,tmp_path/'pred.npz')
    p=tmp_path/'spec.json'
    p.write_text(json.dumps({'dataset_doi':'synthetic-only','license':'synthetic',
      'cases':[{'case':1,'reference':'ref.npz','prediction':'pred.npz'}]}))
    report=evaluate(p); assert report['cases'][0]['metrics']['dice']==1.
    assert report['cases'][0]['reference_sha256']==report['cases'][0]['prediction_sha256']
