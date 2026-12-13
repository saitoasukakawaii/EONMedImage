import numpy as np
import pytest
from eonmedimage.core.image import Spatial
from eonmedimage.hemodynamics.flow import FlowSeries
from eonmedimage.hemodynamics.reference import sampled_reference_plane,compare_periodic,spatial_from_affine

def test_reference_plane_units_and_normal():
    sp=Spatial([0,0,0],[1,1,1])
    v=np.zeros((3,9,9,9,3)); v[...,2]=2
    s=FlowSeries(v,[0,.1,.2],spatial_from_affine(sp.affine))
    m=np.ones((9,9,9),bool)
    q=sampled_reference_plane(s,m,sp,[4,4,4],[0,0,1],2.,1.)
    # 13 lattice points in closed disc r=2; 2 m/s × 13 mm².
    np.testing.assert_allclose(q,26e-6)
    r=sampled_reference_plane(s,m,sp,[4,4,4],[0,0,-1],2.,1.)
    np.testing.assert_allclose(r,-q)
    assert compare_periodic(s.times_s,q,q,.3)['peak_normalized_max_error']==0

def test_prepared_workflow_requires_review(tmp_path):
    import os
    if os.environ.get('MEDIMG_PLC')!='1': pytest.skip('requires EONMesh backend')
    from test_medimg_19_26 import mini,rules
    from eonmedimage.exchange.dissection import export_dissection
    from eonmedimage.exchange.fsi_workflow import prepare_fsi
    from eonmesh.bundle import check
    import json
    d=export_dissection(tmp_path/'anatomy',mini())
    spec={'reviewed':False,'boundary_rules':rules(),'physics':{'dt':.001,'steps':1,'density':1060.,
           'viscosity':.004,'solid_density':1100.,'young':1e5,'poisson':.3,'pressure':1.,'inlet':{'tag':1,'value':[0,0,.001]}}}
    with pytest.raises(ValueError,match='reviewed'): prepare_fsi(d,spec,tmp_path/'rejected')
    spec['reviewed']=True
    root=prepare_fsi(d,spec,tmp_path/'out')
    assert json.loads((root/'qualification.json').read_text())['state']=='PREPARED_NOT_SOLVED'
    assert check(root/'mesh')['mode']=='fsi'
    assert not (root/'results').exists()


def test_inlet_rim_conflict_rejected(tmp_path):
    import os
    if os.environ.get('MEDIMG_PLC')!='1': pytest.skip('requires EONMesh backend')
    from test_medimg_19_26 import mini,rules
    from eonmedimage.exchange.dissection import export_dissection
    from eonmedimage.exchange.fsi_workflow import prepare_fsi
    d=export_dissection(tmp_path/'anatomy',mini())
    spec={'reviewed':True,'boundary_rules':rules(),'physics':{'dt':.001,'steps':1,'density':1060.,
           'viscosity':.004,'solid_density':1100.,'young':1e5,'poisson':.3,'pressure':1.,
           'inlet':{'tag':1,'flow_rate':{'mean':1e-9,'amplitude':0.,'period':1.,'axis':2,
                    'lower':[.00025,.00025,-.00025],'upper':[.00375,.00275,-.00025]}}}}
    with pytest.raises(ValueError,match='homogeneous/interface'):
        prepare_fsi(d,spec,tmp_path/'out')
    assert not (tmp_path/'out').exists()
