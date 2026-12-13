import json
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.vascular.dissection import phantom,from_combined_lumen
from eonmedimage.vascular.interfaces import material_interfaces,dissection_labels
from eonmedimage.exchange.dissection import export_dissection,load_dissection,check_dissection
from eonmedimage.exchange.bundle import digest


def test_residual_candidates_and_invalid_component():
    d=phantom()
    got=from_combined_lumen(d.true_lumen,d.false_lumen,d.flap,d.fluid_mask(),wall=d.wall)
    assert len(got.tears)==2
    assert sorted(t['tl_contact_mm2'] for t in got.report()['tears'])==[6.25,8.75]
    np.testing.assert_array_equal(got.fluid_mask().data,d.fluid_mask().data)
    full=d.fluid_mask().data.copy(); full[0,0,0]=1
    with pytest.raises(ValueError,match='touch both'):
        from_combined_lumen(d.true_lumen,d.false_lumen,d.flap,d.true_lumen.with_data(full,'mask'))
    full=d.fluid_mask().data|d.flap.data
    with pytest.raises(ValueError,match='overlaps flap'):
        from_combined_lumen(d.true_lumen,d.false_lumen,d.flap,d.true_lumen.with_data(full,'mask'))


@pytest.mark.parametrize('direction',[np.eye(3),np.diag([-1,1,1]),[[0,-1,0],[1,0,0],[0,0,1]]])
def test_two_voxels_analytic_interface(direction):
    data=np.zeros((2,1,1),np.uint8); data[0]=1; data[1]=3
    sp=Spatial([10,20,30],[2,3,4],direction)
    m=material_interfaces(ImageVolume(data,sp,'label'))
    assert len(m.points)==12
    assert len(m.triangles)==22  # 10 exterior squares and one shared square
    assert len(np.unique(np.sort(m.triangles,axis=1),axis=0))==22
    faces=m.fluid_to_solid([1],[3])
    assert faces.shape==(2,3)
    a,b,c=m.points[faces].transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    np.testing.assert_allclose(normal,np.tile(12*sp.direction[:,0],(2,1)))
    assert m.pair_areas()==pytest.approx({'0:1':40.,'0:3':40.,'1:3':12.})
    back=m.fluid_to_solid([3],[1])
    np.testing.assert_array_equal(back,faces[:,::-1])
    with pytest.raises(ValueError,match='quad limit'):
        material_interfaces(ImageVolume(data,sp,'label'),max_quads=1)


def test_dissection_shared_interface_areas():
    d=phantom(); labels,names,fluid,solid=dissection_labels(d)
    m=material_interfaces(labels); areas=m.pair_areas()
    assert names[100]=='tear:proximal' and names[101]=='tear:distal'
    assert areas['1:100']==areas['2:100']==8.75
    assert areas['1:101']==areas['2:101']==6.25
    faces=m.fluid_to_solid(fluid,solid)
    assert len(faces)>0
    assert len(np.unique(np.sort(faces,axis=1),axis=0))==len(faces)
    assert not set(fluid)&set(solid)
    assert len(np.unique(m.triangles))==len(m.points)


def test_bundle_rederive_and_tamper(tmp_path):
    path=export_dissection(tmp_path/'case',phantom())
    assert check_dissection(path)['report']['fluid_components']==1
    assert len(load_dissection(path).tears)==2
    a=path/'anatomy.json'; info=json.loads(a.read_text())
    info['report']['fluid_components']=2; a.write_text(json.dumps(info))
    with pytest.raises(ValueError,match='checksum'): load_dissection(path)
    p=path/'manifest.json'; manifest=json.loads(p.read_text())
    manifest['files']['anatomy.json']=digest(a); p.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='report mismatch'): load_dissection(path)


def test_interface_cli(tmp_path):
    from eonmedimage.cli import main
    from eonmedimage.io.volume import write_volume
    d=phantom()
    spec={}
    for name,volume in [('true_lumen',d.true_lumen),('false_lumen',d.false_lumen),
                        ('flap',d.flap),('combined_lumen',d.fluid_mask())]:
        filename=name+'.npz'; write_volume(volume,tmp_path/filename); spec[name]=filename
    cfg=tmp_path/'labels.json'; cfg.write_text(json.dumps(spec))
    root=tmp_path/'case'; assert main(['dissection',str(cfg),str(root)])==0
    assert main(['dissection-check',str(root)])==0
    out=tmp_path/'interfaces.npz'
    assert main(['dissection-interfaces',str(root),str(out)])==0
    with np.load(out,allow_pickle=False) as f:
        meta=json.loads(f['metadata_json'].item())
        assert meta['role']=='reference_only_not_solver_mesh'
        assert f['fluid_to_solid_triangles'].shape[1]==3
        assert f['triangles'].max()<len(f['points_mm'])
    assert main(['dissection-interfaces',str(root),str(out)])==2
