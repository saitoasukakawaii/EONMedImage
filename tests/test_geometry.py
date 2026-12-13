import numpy as np
import pytest
from eonmedimage.core.image import Spatial,ImageVolume
from eonmedimage.reconstruction import mask_to_surface,clip_plane,write_vtp
from eonmedimage.phantoms import tube
from eonmedimage.vascular.paths import VesselPath,image_paths
from eonmedimage.vascular.contours import frames,reslice,extract_contour,signed_area,circle,loft
from eonmedimage.vascular.tree import Branch,validate_tree,morphology
from eonmedimage.exchange.bundle import export_bundle,check_bundle,port_geometry


def test_marching_cubes_physical_volume_reflection():
    shape=(45,45,45); xyz=np.moveaxis(np.indices(shape),0,-1)-22
    mask=np.linalg.norm(xyz*.5,axis=-1)<=7
    sp=Spatial([11,13,15],[.5]*3,np.diag([-1,1,1]))
    s=mask_to_surface(ImageVolume(mask,sp,'mask')); q=s.quality()
    assert q['components']==1 and q['boundary_edges']==0 and q['nonmanifold_edges']==0
    assert q['signed_volume_mm3']==pytest.approx(4/3*np.pi*7**3,rel=.03)
    np.testing.assert_allclose(s.points.mean(axis=0),sp.world([22]*3),atol=.05)


def test_centerline_physical_units_and_disconnection():
    _,mask=tube(spacing=(.5,.5,.75))
    p=image_paths(mask,[[0,0,-10]][0],[[0,0,10]])[0]
    assert p.arc_length[-1]==pytest.approx(19.5,abs=.8)
    np.testing.assert_allclose(p.points[:,:2],0,atol=.5)
    assert np.median(p.radii)==pytest.approx(5,abs=.5)
    m=mask.data.copy(); m[:,:,30]=False
    with pytest.raises(ValueError,match='disconnected'): image_paths(mask.with_data(m,'mask'),[0,0,-10],[[0,0,10]])


def test_reslice_contour_and_loft():
    _,mask=tube(); path=VesselPath([[0,0,-8],[0,0,0],[0,0,8]])
    fs=frames(path); g,a=reslice(mask,fs[1],8,.25); c=extract_contour(g,a,.5)
    assert signed_area(c)==pytest.approx(np.pi*25,rel=.07)
    s=loft(fs,[circle(5,128)]*3,n=128)
    assert len(s.boundary_loops())==2
    assert s.quality()['area_mm2']==pytest.approx(2*np.pi*5*16,rel=.005)
    for f in fs: np.testing.assert_allclose(np.cross(f.u,f.v),f.tangent,atol=1e-8)
    with pytest.raises(ValueError): loft(fs,[np.array([[0,0],[1,1],[0,1],[1,0]])]*3)


def test_curved_frames_transport():
    path=VesselPath([[0,0,0],[1,0,2],[3,0,3],[5,1,3]])
    for a,b in zip(frames(path)[:-1],frames(path)[1:]): assert a.u@b.u>0


def test_explicit_branch_tree():
    b=[Branch('root',VesselPath([[0,0,0],[0,0,4]])), Branch('left',VesselPath([[0,0,4],[-2,0,8]]),'root','left',2), Branch('right',VesselPath([[0,0,4],[2,0,8]]),'root','right',100)]
    assert validate_tree(b)['root']=='root'
    assert morphology(VesselPath([[0,0,0],[0,0,1],[0,0,2]],[1,2,3]))['curvature_per_mm']==[0,0,0]
    with pytest.raises(ValueError): validate_tree([b[0],b[1],Branch('other',b[2].path,'root','',2)])
    with pytest.raises(ValueError): validate_tree([b[0],Branch('bad',b[1].path,'missing','',2)])


def test_bundle_integrity_and_port_semantics(tmp_path):
    s=loft(frames(VesselPath([[0,0,-5],[0,0,5]])),[circle(2)]*2)
    ports=[{'name':'inlet','tag':1,'center_mm':[0,0,-5]},{'name':'outlet','tag':100,'center_mm':[0,0,5]}]
    d=export_bundle(tmp_path/'case',s,ports,tolerance_mm=.1,wall_thickness_mm=.2)
    manifest=check_bundle(d); assert len(manifest['files'])==6
    assert 'geometry/lumen.obj' in manifest['files']
    assert all('\\' not in name for name in manifest['files'])
    with pytest.raises(FileExistsError): export_bundle(d,s,ports)
    with pytest.raises(ValueError): export_bundle(tmp_path/'bad',s,[ports[0],{**ports[1],'center_mm':[0,0,-5]}])
    assert not (tmp_path/'bad').exists()
    (d/'geometry/lumen.obj').write_text('tampered')
    with pytest.raises(ValueError,match='checksum'): check_bundle(d)


def test_clipping_ports_and_vtp(tmp_path):
    pytest.importorskip('vtkmodules')
    _,m=tube(); s=mask_to_surface(m)
    s=clip_plane(s,[0,0,-9.75],[0,0,1]); s=clip_plane(s,[0,0,9.75],[0,0,-1])
    ports=port_geometry(s); assert len(ports)==2
    for p,z in zip(ports,[-9.75,9.75]):
        assert p['center_mm'][2]==pytest.approx(z,abs=1e-6)
        assert p['area_mm2']==pytest.approx(np.pi*25,rel=.07)
    write_vtp(s,tmp_path/'s.vtp'); assert (tmp_path/'s.vtp').stat().st_size>0


def test_y_phantom_two_distinct_outlet_paths():
    from eonmedimage.phantoms import bifurcation
    _,mask,start,ends=bifurcation()
    paths=image_paths(mask,start,ends)
    assert len(paths)==2
    for path,end in zip(paths,ends):
        np.testing.assert_allclose(path.points[0],start)
        np.testing.assert_allclose(path.points[-1],end)
        idx=np.rint(mask.spatial.index(path.points)).astype(int)
        assert mask.data[tuple(idx.T)].all()
    assert paths[0].points[-1,0]<0<paths[1].points[-1,0]
    assert mask_to_surface(mask).quality()['components']==1


def test_tapered_loft_area_and_cross_sections():
    path=VesselPath([[0,0,0],[0,0,10],[0,0,20]])
    s=loft(frames(path),[circle(r,96) for r in (4,3,2)],n=96)
    a=sorted(port_geometry(s),key=lambda x:x['center_mm'][2])
    assert len(a)==2
    assert a[0]['area_mm2']==pytest.approx(np.pi*16,rel=.002)
    assert a[1]['area_mm2']==pytest.approx(np.pi*4,rel=.002)
