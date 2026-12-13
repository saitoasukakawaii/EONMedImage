import json
import numpy as np
import pytest
from eonmedimage.exchange.cardio_network import tree_from_paths,network_si
from eonmedimage.exchange.native_cardio1d import native_config,export_native,verify_native
from eonmedimage.exchange.network_workflow import export_network
from eonmedimage.exchange.port_crosswalk import match_patch_geometry
from eonmedimage.exchange.registered_flow import transform_flow
from eonmedimage.vascular.paths import VesselPath
from eonmedimage.core.image import Spatial
from eonmedimage.hemodynamics.flow import FlowSeries
from eonmedimage.hemodynamics.boundary_map import map_patch

def example():
    paths=[VesselPath([[0,0,0],[0,0,6],[0,0,10],[-6,0,18]],[3,2.9,2.8,2.5]),
           VesselPath([[0,0,0],[0,0,6],[0,0,10],[6,0,18]],[3,2.9,2.8,2.6])]
    b=tree_from_paths(paths,[2,100])
    wall={x.id:{'young_pa':700000.,'thickness_mm':.1*x.path.radii,'source':'user_assumption'} for x in b}
    return network_si(b,density=1060.,viscosity=.004,wall=wall)

def settings():
    return {'reviewed':True,'reference_pressure_pa':10000.,'external_pressure_pa':0.,
            'pressure_reference':'common_static_pressure_datum','period_s':.8,'max_dx_m':.001}

def test_native_geometry_and_port_ids():
    net=example(); cfg,r=native_config(net,**settings())
    assert len(cfg['network'])==3 and len(r['ports'])==3
    assert sorted(x['native_node'] for x in r['ports'])==[1,3,4]
    assert sorted(x['patch_tag'] for x in r['ports'])==[1,2,100]
    for v in cfg['network']:
        assert v['Pd']==10000. and v['gamma_profile']==2 and v['hR']==pytest.approx(.1)
        assert np.allclose(np.diff(v['xLists']),v['L']/v['M'])
    assert all(x['relative_volume_error']<.02 for x in r['geometry'])
    assert all(x['relative_resistance_error']<.03 for x in r['geometry'])
    net['branches'][0]['wall_thickness_m']=[.0002,.0003,.0002]
    with pytest.raises(ValueError,match='arbitrary variable'):
        native_config(net,**settings())

def test_crosswalk_same_and_adjacent_signs():
    _,r=native_config(example(),**settings())
    patches=[{'patch_tag':p['patch_tag'],'center_lps_m':p['point_lps_m'],
              'outward_normal_lps':p['outward_axis_lps'],'area_m2':p['reference_area_m2']} for p in r['ports']]
    options={'reviewed':True,'relation':'same_anatomical_domain','position_tol_m':.0001,'area_relative_tol':.05}
    out=match_patch_geometry(r,patches,**options)
    assert all(x['mesh_outward_to_native_outward_sign']==1 for x in out['ports'])
    options['relation']='adjacent_coupled_domain'
    with pytest.raises(ValueError,match='sign mismatch'): match_patch_geometry(r,patches,**options)
    for p in patches: p['outward_normal_lps']=(-np.array(p['outward_normal_lps'])).tolist()
    assert all(x['mesh_outward_to_native_outward_sign']==-1 for x in match_patch_geometry(r,patches,**options)['ports'])
    patches[0]['center_lps_m']=[10,0,0]
    with pytest.raises(ValueError,match='geometry/sign'): match_patch_geometry(r,patches,**options)

def test_registered_flow_rotation_preserves_flux():
    v=np.zeros((2,3,3,3,3)); v[...,2]=.02
    s=FlowSeries(v,[0,.5],Spatial())
    A=np.eye(4); A[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]; A[:3,3]=[10,20,30]
    target=transform_flow(s,A,reviewed=True)
    np.testing.assert_allclose(target.velocity[0,0,0,0],[.02,0,0])
    p=np.array([[0,0,0],[2,0,0],[2,2,0],[0,2,0],[1,1,0]],float)
    f=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    u,r=map_patch(s,p*.001,f,fixed_nodes=[0,1,2,3],max_correction_m_s=.1)
    u2,r2=map_patch(target,(p@A[:3,:3].T+A[:3,3])*.001,f,fixed_nodes=[0,1,2,3],max_correction_m_s=.1)
    np.testing.assert_allclose(u2,u@A[:3,:3].T,atol=1e-12)
    np.testing.assert_allclose(r2['mapped_outward_m3_s'],r['mapped_outward_m3_s'])
    A[0,0]=2
    with pytest.raises(ValueError,match='proper rigid'): transform_flow(s,A,reviewed=True)

def test_native_bundle_hashes(tmp_path):
    path=tmp_path/'paths.json'
    path.write_text(json.dumps({'coordinate_system':'LPS','units':'mm','paths':[{'points':[[0,0,0],[0,0,10]],'radii_mm':[2,2]}]}))
    spec={'paths_json':path.name,'outlet_tags':[2],'density_kg_m3':1060.,'viscosity_pa_s':.004,
          'wall_default':{'young_pa':7e5,'thickness_mm':.2,'source':'user_assumption'}}
    root=export_network(spec,tmp_path,tmp_path/'neutral')
    out=export_native(root,settings(),tmp_path/'native')
    assert verify_native(out)['ports'][0]['native_node']==1
    with (out/'cardio1d.yaml').open('a') as f: f.write(' ')
    with pytest.raises(ValueError,match='checksum'): verify_native(out)
