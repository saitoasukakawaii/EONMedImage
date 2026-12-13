import json
import os
import numpy as np
import pytest
from test_medimg_19_26 import mini,rules
from eonmedimage.vascular.dissection import Dissection
from eonmedimage.vascular.tetmesh import tetrahedralize,boundary_tags
from eonmedimage.vascular.plc import audit_complex,smooth_joint,remesh_tetgen,collision_gate
from eonmedimage.exchange.dissection import export_dissection,load_dissection

def test_multiple_false_lumen_components(tmp_path):
    d=mini(); cut=d.false_lumen.data & (np.indices(d.false_lumen.shape)[2]==4)
    fl=d.false_lumen.with_data(d.false_lumen.data&~cut)
    wall=d.wall.with_data(d.wall.data|cut)
    with pytest.raises(ValueError,match='face-connected'):
        Dissection(d.true_lumen,fl,d.flap,d.tears,wall)
    multi=Dissection(d.true_lumen,fl,d.flap,d.tears,wall,allow_disconnected_false_lumen=True)
    report=multi.report()
    assert report['fluid_components']==1
    assert len(report['false_lumen_components'])==2
    assert all(x['connected_to_true_lumen'] for x in report['false_lumen_components'])
    assert sorted(x['contacting_tears'] for x in report['false_lumen_components'])==[['a'],['b']]
    out=export_dissection(tmp_path/'multi',multi)
    assert load_dissection(out).report()==report
    assert len(tetrahedralize(multi).cells)==len(tetrahedralize(d).cells)
    pocket=Dissection(d.true_lumen,fl,d.flap.with_data(d.flap.data|d.tears[1].mask.data),(d.tears[0],),wall,
                      allow_disconnected_false_lumen=True)
    assert pocket.report()['fluid_components']==2
    with pytest.raises(ValueError,match='isolated fluid'):
        tetrahedralize(pocket)

@pytest.mark.skipif(os.environ.get('MEDIMG_PLC')!='1',reason='requires real CGAL and TetGen')
def test_real_cgal_and_joint_smoothing():
    crossing=np.array([[0,0,0],[2,0,0],[0,2,0],[.5,.5,-1],[.5,.5,1],[1.5,.5,0]])
    with pytest.raises(ValueError,match='intersection|contact'):
        collision_gate(crossing,np.array([[0,1,2],[3,4,5]]))
    m=tetrahedralize(mini())
    assert audit_complex(m)['collision_free']
    s,report=smooth_joint(m,rules(),iterations=2,max_label_volume_change=.1)
    assert report['collision']['collision_free']
    assert report['moved_exterior_nodes']>0 and report['moved_internal_nodes']>0
    assert report['max_label_volume_change']<=.1+1e-12
    tags=boundary_tags(m,rules())
    fixed=np.unique(m.exterior_faces[tags!=14])
    np.testing.assert_array_equal(m.points[fixed],s.points[fixed])
    assert np.min(s.metrics()[0])>0
    print('JOINT_SMOOTH',json.dumps(report,sort_keys=True))

@pytest.mark.skipif(os.environ.get('MEDIMG_PLC')!='1',reason='requires real CGAL and TetGen')
def test_real_multiregion_tetgen(tmp_path):
    from eonmesh.bundle import build,check
    from eonmesh.topology import audit_bundle
    m=tetrahedralize(mini())
    out=tmp_path/'mesh.npz'
    receipt=remesh_tetgen(m,rules(),out,max_volume_mm3=.05)
    assert receipt['tetrahedra']>0 and receipt['material_components']==6
    recipe={'version':1,'units':'mm','geometry':{'type':'labelled_tet','path':'mesh.npz'},'quality':{'min_mean_ratio':.005}}
    p=tmp_path/'recipe.json'; p.write_text(json.dumps(recipe))
    q=build(p,tmp_path/'bundle')
    assert check(tmp_path/'bundle')==q and audit_bundle(tmp_path/'bundle')['strict_pass']
    assert q['interface_nodes']==receipt['interface_nodes']
    print('MULTIREGION_TETGEN',json.dumps(receipt,sort_keys=True))
