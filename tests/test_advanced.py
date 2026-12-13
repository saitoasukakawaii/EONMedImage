import numpy as np
import pytest
from eonmedimage.core.image import Spatial,ImageVolume
from eonmedimage.vascular.dissection import Dissection,Tear,phantom
from eonmedimage.vascular.wall import assumed,distance_estimate
from eonmedimage.hemodynamics.flow import (phase_to_velocity,background_phase,integrate_pcmri,FlowSeries,cycle_volume,read_flow,write_flow,write_waveform)
from eonmedimage.vascular.contours import Frame
from eonmedimage.registration import resample_affine
from eonmedimage.validation import segmentation_metrics


def test_dissection_two_tears():
    d=phantom(); r=d.report()
    assert r['fluid_components']==1 and len(r['tears'])==2
    # Independent rectangular contact areas: 7x5 and 5x5 faces, .25 mm² each.
    assert [t['tl_contact_mm2'] for t in r['tears']]==[8.75,6.25]
    assert [t['fl_contact_mm2'] for t in r['tears']]==[8.75,6.25]
    assert d.surfaces()['fluid'].quality()['components']==1
    closed=d.flap.with_data(d.flap.data|d.tears[0].mask.data|d.tears[1].mask.data,'mask')
    assert Dissection(d.true_lumen,d.false_lumen,closed).report()['fluid_components']==2


def test_dissection_reject_overlap_and_unannotated():
    d=phantom()
    with pytest.raises(ValueError,match='exclusive'): Dissection(d.true_lumen,d.true_lumen,d.flap)
    with pytest.raises(ValueError,match='unlabelled'):
        Dissection(d.true_lumen.with_data(d.true_lumen.data|d.tears[0].mask.data,'mask'),d.false_lumen,d.flap)
    with pytest.raises(ValueError,match='touch both'):
        Dissection(d.true_lumen,d.false_lumen,d.flap,(Tear('wall',d.wall.with_data(np.indices(d.wall.shape)[0]==0,'mask')),))


def test_wall_estimate_and_assumption():
    a=np.zeros((11,11,11),bool); b=a.copy(); a[4:7,4:7,4:7]=1; b[3:8,3:8,3:8]=1
    sp=Spatial(spacing=[.5,.5,.5]); p,t=distance_estimate(ImageVolume(a,sp,'mask'),ImageVolume(b,sp,'mask'))
    assert len(p)==26; np.testing.assert_allclose(t.value_mm,1.)
    assert t.source=='image_derived_estimate'; assert assumed(.8).source=='user_assumption'
    np.testing.assert_allclose(assumed(.8).sensitivity([.5,2])[1].value_mm,1.6)


def test_pcmri_units_sign_alias_background(tmp_path):
    phases=np.array([-np.pi/2,np.pi/2]); np.testing.assert_allclose(phase_to_velocity(phases,2.),[-1,1]); np.testing.assert_allclose(phase_to_velocity(phases,2.,wrap_cycles=np.array([1,0])),[3,1]); assert background_phase(np.full((3,3),.3),np.ones((3,3),bool))==pytest.approx(.3)
    u=np.broadcast_to(np.array([.5,-.25])[:,None,None],(2,4,5)); mask=np.ones((4,5),bool)
    q=integrate_pcmri(u,mask,[2,3]); np.testing.assert_allclose(q,[60e-6,-30e-6]); assert cycle_volume([0,.5],q,1)==pytest.approx(15e-6)
    write_waveform([0,.5],q,tmp_path/'flow.csv'); assert (tmp_path/'flow.csv').read_text().startswith('time_s,flow_m3_s')


def test_flow4d_rotated_grid_and_roundtrip(tmp_path):
    sp=Spatial([10,20,30],[2,2,2],[[0,-1,0],[1,0,0],[0,0,1]])
    velocity=np.zeros((2,7,7,7,3)); velocity[...,2]=2
    s=FlowSeries(velocity,[0,.5],sp); f=Frame(sp.world([3,3,3]),[1,0,0],[0,1,0],[0,0,1]); grid=np.array([-2,0,2]); mask=np.ones((3,3),bool)
    prof,q=s.sample_plane(f,grid,grid,mask); np.testing.assert_allclose(q,72e-6)
    f2=Frame(f.origin,[1,0,0],[0,-1,0],[0,0,-1]); np.testing.assert_allclose(s.sample_plane(f2,grid,grid,mask)[1],-q)
    write_flow(s,tmp_path/'flow.npz'); r=read_flow(tmp_path/'flow.npz'); assert r.spatial.same(s.spatial); np.testing.assert_array_equal(r.velocity,s.velocity)
    with pytest.raises(ValueError,match='outside'): s.sample_plane(f,[-20,0,20],grid,mask)


def test_affine_fixed_to_moving():
    a=np.zeros((9,9,9),np.uint8); a[4,4,4]=1; sp=Spatial([3,4,5],[2,1,1],[[0,-1,0],[1,0,0],[0,0,1]])
    m=ImageVolume(a,sp,'mask'); fixed=ImageVolume(np.zeros_like(a),sp,'mask'); transform=np.eye(4); transform[:3,3]=sp.matrix@[1,0,0]
    got=resample_affine(m,fixed,transform); assert np.array_equal(np.argwhere(got.data),[[3,4,4]]) and got.spatial.same(fixed.spatial)


def test_metrics_and_end_to_end(tmp_path):
    from eonmedimage.phantoms import tube
    from eonmedimage.segmentation import threshold
    from eonmedimage.reconstruction import mask_to_surface,clip_plane
    from eonmedimage.exchange.bundle import export_bundle,check_bundle
    pytest.importorskip('vtk')
    image,ref=tube(); pred=threshold(image,200,400); q=segmentation_metrics(pred,ref)
    assert q=={'dice':1.,'iou':1.,'hd95_mm':0.,'assd_mm':0.,'volume_relative_error':0.}
    surf=clip_plane(clip_plane(mask_to_surface(pred),[0,0,-10],[0,0,1]),[0,0,10],[0,0,-1])
    bundle=export_bundle(tmp_path/'bundle',surf,[{'name':'inlet','tag':1,'center_mm':[0,0,-10]},{'name':'outlet','tag':2,'center_mm':[0,0,10]}]); assert check_bundle(bundle)['version']==1


def test_monai_adapter():
    pytest.importorskip('monai'); torch=pytest.importorskip('torch')
    from eonmedimage.ai import monai_infer
    class Model(torch.nn.Module):
        def forward(self,x): return torch.cat([-x,x],dim=1)
    x=np.arange(8**3,dtype=float).reshape((8,8,8))-200; v=ImageVolume(x)
    label=monai_infer(v,Model(),[4,4,4],mean=0,std=1); np.testing.assert_array_equal(label.data,x>0)


def test_sitk_registration_identity():
    pytest.importorskip('SimpleITK')
    from eonmedimage.registration import register,displacement_at
    x,y,z=np.indices((24,24,24)); a=np.exp(-((x-10)**2+(y-13)**2*1.4+(z-11)**2*.8)/18)+.3*np.exp(-((x-17)**2+(y-7)**2+(z-15)**2)/8)
    v=ImageVolume(a); out,t,report=register(v,v,iterations=30)
    assert out.spatial.same(v.spatial) and np.mean((out.data-a)**2)<1e-3
    assert np.linalg.norm(displacement_at([[10,13,11]],t))<1.


def test_flow_component_basis_and_cli(tmp_path):
    from eonmedimage.io.volume import write_volume
    from eonmedimage.hemodynamics.flow import flow_from_components
    from eonmedimage.cli import main
    import json
    sp=Spatial([0,0,0],[1,1,1],[[0,-1,0],[1,0,0],[0,0,1]])
    paths=[]
    for i,n in enumerate([100,200,300]):
        p=tmp_path/f'component{i}.npz'; write_volume(ImageVolume(np.full((7,7,7),n),sp),p); paths.append(p)
    f=flow_from_components([paths,paths],[0,.5],basis='image_axes',velocity_units='cm/s')
    np.testing.assert_allclose(f.velocity[0,0,0,0],[-2,1,3]);
    f=flow_from_components([paths,paths],[0,.5],basis='RAS',velocity_units='cm/s'); np.testing.assert_allclose(f.velocity[0,0,0,0],[-1,-2,3])
    cfg=tmp_path/'spec.json'; cfg.write_text(json.dumps({'frames':[[p.name for p in paths]]*2,'times_s':[0,.5],'basis':'LPS','velocity_units':'cm/s'}))
    dest=tmp_path/'flow.npz'; assert main(['flow-import',str(cfg),str(dest)])==0
    mask=tmp_path/'mask.npy'; np.save(mask,np.ones((3,3),bool)); cfg.write_text(json.dumps({'origin_mm':sp.world([3,3,3]).tolist(),'u':[1,0,0],'v':[0,1,0],'normal':[0,0,1],'u_mm':[-1,0,1],'v_mm':[-1,0,1],'mask_npy':mask.name}))
    out=tmp_path/'q.csv'; assert main(['flow-plane',str(dest),str(cfg),str(out)])==0
    q=np.loadtxt(out,delimiter=',',skiprows=1); np.testing.assert_allclose(q[:,1],27e-6)


def test_dissection_export_cli(tmp_path):
    from eonmedimage.cli import main
    from eonmedimage.exchange.bundle import digest
    import json
    d=tmp_path/'d'; assert main(['dissection-phantom',str(d)])==0
    m=json.loads((d/'manifest.json').read_text()); assert m['schema']=='eonmedimage.dissection-research'; assert 'eonmesh.json' not in m['files']
    assert 'masks/true_lumen.npz' in m['files']
    assert all('\\' not in name for name in m['files'])
    assert all(digest(d/p)==sha for p,sha in m['files'].items())
    a=json.loads((d/'anatomy.json').read_text()); assert a['geometry_role']=='visualization_only_not_conforming_FSI'; assert len(a['tear_files'])==2
