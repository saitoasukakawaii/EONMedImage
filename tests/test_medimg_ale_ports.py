import json
import os
import numpy as np
import pytest
from eonmedimage.exchange.ale_ports import plane_port,prepare_ale,verify_ale
from eonmedimage.exchange.bundle import digest
from test_medimg_fixed_ports import make_mesh,spec


def test_exact_cartesian_plane_and_orientation():
    p=np.array([[0,0,0],[0,1,0],[0,1,1],[0,0,1]],float)
    f=np.array([[0,1,2],[0,2,3]])
    r=plane_port(p,f,0)
    assert r['pressure_area_m2']==1 and r['outward_normal_lps']==[1,0,0]
    q=p.copy();q[3,0]=1e-14
    with pytest.raises(ValueError,match='exact Cartesian'):plane_port(q,f,0)
    with pytest.raises(ValueError,match='orientation'):plane_port(p,np.array([[0,1,2],[0,3,2]]),0)


def ale_spec():
    old=spec()
    return {'reviewed':True,'boundary_model':'reviewed_fixed_normal_full_cap',
            'ports':[{'tag':1,'axis':0,'solid_end_tag':11},{'tag':2,'axis':0,'solid_end_tag':12}],
            'physics':old['physics'],'solver':old['solver'],'wall_supports':[{'tag':14,'stiffness':20.,'damping':.5}]}


@pytest.mark.skipif(os.environ.get('MEDIMG_ALE_RUNTIME')!='1',reason='requires actual EONMesh')
def test_actual_full_cap_bytes_and_supports(tmp_path):
    source=make_mesh(tmp_path); old=digest(source/'manifest.json')
    s=ale_spec();out=prepare_ale(source,s,tmp_path/'ale')
    report=verify_ale(source,out)
    assert len(report['ports'])==2 and report['geometry_and_tags_unchanged']
    assert all(p['retained_area_fraction']==1 and p['shared_rim_nodes']>0 for p in report['ports'])
    assert report['runtime_external_normal_axes']=={'1':0,'2':0}
    assert digest(source/'manifest.json')==old
    assert all(digest(source/n)==digest(out/n) for n in ('fluid.msh','solid.msh'))
    c=json.loads((out/'case.yaml').read_text())['fsi']['domains']
    assert c['pressure_tags']==[1,2] and c['fluid_constraints']==[]
    assert all(x['components']==[0] for x in c['mesh_constraints']+c['solid_constraints'])
    bad=ale_spec();bad['ports'][0]['solid_end_tag']=12;bad['ports'][1]['solid_end_tag']=11
    with pytest.raises(ValueError,match='same oriented'):prepare_ale(source,bad,tmp_path/'bad')
    with (out/'case.yaml').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='checksum'):verify_ale(source,out)
