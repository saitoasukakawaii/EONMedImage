import json
import os
import numpy as np
import pytest
from eonmedimage.exchange.fixed_ports import fixed_port_plan,prepare_external_fsi,verify_external_fsi
from eonmedimage.exchange.bundle import digest


def cap():
    # 3x3 square grid with a separate interface-node triangle. A two-ring
    # cap is needed to retain free velocity nodes after constraining the rim.
    xy=np.indices((5,5)).reshape(2,-1).T.astype(float)*.001
    p=np.c_[xy,np.zeros(len(xy))]
    f=[]
    for i in range(4):
        for j in range(4):
            a=i*5+j;b=a+5;c=b+1;d=a+1
            f.extend([[a,b,c],[a,c,d]])
    # extra interface triangles incident only to the outer cap ring.
    # Use the full ring in a strip so every shared node is represented.
    ring=[0,5,10,15,20,21,22,23,24,19,14,9,4,3,2,1]
    q=np.vstack([p,p[ring]+[0,0,.001]])
    for k,a in enumerate(ring):
        b=ring[(k+1)%len(ring)];c=25+k;d=25+(k+1)%len(ring)
        f.extend([[a,c,b],[b,c,d]])
    tags=np.r_[np.ones(32,int),np.full(32,3)]
    interface=np.unique(np.asarray(f)[tags==3])
    return q,np.asarray(f),tags,interface,interface.copy()


def test_cap_requires_review_and_retained_area():
    p,f,t,i,c=cap()
    kw={'pressure_tags':[1],'reviewed':True,'cap_policy':'strict','minimum_area_fraction':.2}
    with pytest.raises(ValueError,match='shared nodes'):fixed_port_plan(p,f,t,i,c,**kw)
    kw['cap_policy']='reviewed_clamped_annulus'
    tags,report=fixed_port_plan(p,f,t,i,c,**kw)
    r=report['ports'][0]
    assert r['retained_area_fraction']==pytest.approx(.25)
    assert r['free_velocity_nodes']==1
    assert r['free_p1_area_weight_m2']>0
    assert np.array_equal(tags[t==3],t[t==3])
    assert not np.isin(f[tags==1],i).any()
    kw['minimum_area_fraction']=.5
    with pytest.raises(ValueError,match='area loss'):fixed_port_plan(p,f,t,i,c,**kw)
    kw['minimum_area_fraction']=.2
    with pytest.raises(ValueError,match='unclamped'):fixed_port_plan(p,f,t,i,np.array([],int),**kw)


def spec():
    return {'reviewed':True,'cap_policy':'reviewed_clamped_annulus','minimum_area_fraction':.6,
            'pressure_tags':[1,2],
            'physics':{'dt':.002,'steps':4,'density':1060.,'viscosity':.004,'solid_density':1100.,'young':1e5,'poisson':.3},
            'solver':{'relative_tolerance':1e-9,'absolute_tolerance':1e-12,'maximum_iterations':30,
                      'fields':{k:{'residual_scale':v} for k,v in [('velocity',1e-3),('pressure',1e-7),('mesh',1e-4),('structure',1e-3)]}}}


def make_mesh(root):
    from eonmesh.bundle import build
    recipe=root/'recipe.json'
    recipe.write_text(json.dumps({'version':1,'units':'mm','geometry':{'type':'tube',
        'stations':[{'x':0,'radius':20,'thickness':3},{'x':40,'radius':20,'thickness':3}],
        'sectors':8,'radial_layers':3,'growth':2.,'wall_layers':1,'axial_size':20.}}))
    build(recipe,root/'mesh')
    return root/'mesh'


@pytest.mark.skipif(os.environ.get('MEDIMG_FIXED_PORT_RUNTIME')!='1',reason='requires pinned EONMesh runtime')
def test_verified_mesh_fixed_core_derived_and_tamper(tmp_path):
    source=make_mesh(tmp_path);before=digest(source/'manifest.json')
    out=prepare_external_fsi(source,spec(),tmp_path/'fixed')
    result=verify_external_fsi(source,out)
    assert result['boundary_model_changed'] and result['geometry_unchanged']
    assert len(result['ports'])==2
    for r in result['ports']:
        assert r['retained_area_fraction']==pytest.approx((6/7)**2)
        assert r['free_velocity_nodes']>0
    assert digest(source/'manifest.json')==before
    cfg=json.loads((out/'case.yaml').read_text())
    assert cfg['time']=={'scheme':'be'} and cfg['fsi']['domains']['pressure_tags']==[1,2]
    assert 'inlet' not in cfg['fsi']
    assert len(cfg['fsi']['domains']['fluid_constraints'])==2
    assert not set(cfg['fsi']['domains']['pressure_tags'])&{x['tag'] for x in cfg['fsi']['domains']['fluid_constraints']}
    with (out/'fluid.msh').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='checksum'):verify_external_fsi(source,out)
