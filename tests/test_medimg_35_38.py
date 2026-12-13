import numpy as np
import pytest
from eonmedimage.core.image import Spatial,ImageVolume
from eonmedimage.vascular.multilabel import seeded_anatomy,semantic_prediction
from eonmedimage.vascular.tear_candidates import contact_candidates
from eonmedimage.vascular.paths import VesselPath
from eonmedimage.vascular.normal_thickness import normal_thickness


def test_seeded_multilabel_no_silent_unknown():
    x,y,z=np.indices((15,5,5)); expected=np.where(x<5,1,np.where(x<10,2,5))
    intensity=np.choose(expected,[0,320,220,0,0,60])
    s=np.zeros(expected.shape,np.uint8); s[2,2,2]=1; s[7,2,2]=2; s[12,2,2]=5
    sp=Spatial(spacing=[.5,1,1]); v=ImageVolume(intensity,sp)
    lab,r=seeded_anatomy(v,ImageVolume(np.ones(s.shape,bool),sp,'mask'),ImageVolume(s,sp,'label'),ambiguity=0)
    assert np.mean(lab.data==expected)>.95 and r['review_required']
    assert lab.data[2,2,2]==1 and lab.data[12,2,2]==5
    with pytest.raises(ValueError,match='unknown prediction'):
        semantic_prediction(lab,{0:0,1:1,2:2})
    np.testing.assert_array_equal(semantic_prediction(lab,{0:0,1:1,2:2,5:5}).data,lab.data)


def test_two_contact_patches_physical_area_and_order():
    shape=(6,9,12); tl=np.zeros(shape,bool); fl=tl.copy()
    tl[1:3,1:8,1:11]=True
    fl[3:5,2:4,2:4]=True; fl[3:5,5:8,8:10]=True
    sp=Spatial([10,20,30],[.5,1.,2.],np.diag([-1.,1.,1.]))
    path=VesselPath(sp.world([[2,4,0],[2,4,11]]))
    r=contact_candidates(ImageVolume(tl,sp,'mask'),ImageVolume(fl,sp,'mask'),path=path)
    assert r['review_required'] and len(r['candidates'])==2
    assert [c['area_mm2'] for c in r['candidates']]==[8.,12.]
    assert r['candidates'][0]['centerline_s_mm']<r['candidates'][1]['centerline_s_mm']
    np.testing.assert_allclose(r['candidates'][0]['mean_oriented_area_normal'],[-1,0,0])
    fl[:3]=False; fl[3]=False
    assert not contact_candidates(ImageVolume(tl,sp,'mask'),ImageVolume(fl,sp,'mask'))['candidates']


def test_normal_ray_nested_spheres():
    sp=Spatial([-8,-8,-8],[.4,.4,.4])
    xyz=sp.world(np.indices((41,41,41)).reshape(3,-1).T)
    r=np.linalg.norm(xyz,axis=1).reshape((41,41,41))
    result=normal_thickness(ImageVolume(r<=3.,sp,'mask'),ImageVolume(r<=4.2,sp,'mask'),max_ray_mm=4)
    assert result['report']['valid_fraction']>.9
    assert result['report']['median_mm']==pytest.approx(1.2,abs=.25)
    assert not result['report']['clinical_resolution_qualified']
    assert np.all(result['thickness_mm'][result['valid']]>0)


def test_unused_vertex_compaction_preserves_exact_triangles(monkeypatch):
    from eonmedimage import reconstruction as r
    p=np.array([[1,1,1],[2,1,1],[1,2,1],[1,1,2],[10,10,10]],float)
    f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]],int)
    monkeypatch.setattr(r,'marching_cubes',lambda *a,**k:(p,f,None,None))
    s=r.mask_to_surface(ImageVolume(np.ones((3,3,3),bool),Spatial(),'mask'))
    assert len(s.points)==4
    np.testing.assert_array_equal(s.points[s.faces],(p-1)[f])
    assert s.quality()['signed_volume_mm3']==pytest.approx(1/6)
    with pytest.raises(ValueError,match='unused=1'):
        r.Surface(p,f)


def test_fixed_tie_break_preserves_default_and_validates_fallback(monkeypatch):
    from eonmedimage import reconstruction as r
    # A tetrahedron of exactly 1 mm³, plus a duplicate in the default output.
    p=np.array([[1,1,1],[3,1,1],[1,4,1],[1,1,2]],float)
    f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]],int)
    calls=[]
    def fake(field,level,*a,**k):
        calls.append(level)
        return p,np.vstack((f,f[0])) if level==.5 else f,None,None
    monkeypatch.setattr(r,'marching_cubes',fake)
    mask=np.zeros((4,4,4),bool); mask[1,1,1]=True
    s=r.mask_to_surface(ImageVolume(mask,Spatial(),'mask'))
    assert calls==[.5,.5001] and s.original_duplicate_faces==1
    assert s.reconstruction_level==.5001
    assert s.quality()['signed_volume_mm3']==pytest.approx(1.)
