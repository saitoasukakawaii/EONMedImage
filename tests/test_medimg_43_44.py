import json
import os
import numpy as np
import pytest
from eonmedimage.workbench import command,ACTIONS

def test_local_workbench_command_is_whitelisted(tmp_path):
    cmd=command('Cardio 0D / 1D network',[str(tmp_path/'spec.json'),str(tmp_path/'out')])
    assert cmd[1:4]==['-m','eonmedimage','network-export']
    with pytest.raises(ValueError): command('shell',['rm -rf /'])
    with pytest.raises(ValueError): command('Prepare 3D FSI',['--help','a','b'])

def test_network_cli_bundle(tmp_path):
    from eonmedimage.cli import main
    path=tmp_path/'paths.json'; path.write_text(json.dumps({'coordinate_system':'LPS','units':'mm','paths':[
        {'points':[[0,0,0],[0,0,10]],'radii_mm':[2,2]}]}))
    s=tmp_path/'spec.json'; s.write_text(json.dumps({'paths_json':path.name,'outlet_tags':[2],
        'density_kg_m3':1060.,'viscosity_pa_s':.004,
        'wall_default':{'young_pa':1e6,'thickness_mm':.1,'source':'user_assumption'}}))
    out=tmp_path/'net'; assert main(['network-export',str(s),str(out)])==0
    n=json.loads((out/'network.si.json').read_text()); assert n['units']=='SI'
    assert n['branches'][0]['length_m']==pytest.approx(.01)
    assert main(['network-export',str(s),str(out)])==2

@pytest.mark.skipif(os.environ.get('EONMEDIMAGE_GUI')!='1',reason='requires Streamlit runtime')
def test_streamlit_workbench_runtime():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import eonmedimage.workbench as workbench
    a=AppTest.from_file(str(Path(workbench.__file__).with_name('workbench_app.py'))).run()
    assert not a.exception and len(a.selectbox)==1
    assert set(a.selectbox[0].options)==set(ACTIONS)|{'AI orthogonal slice editor', 'CPR preview', 'Linked MPR viewer', 'Vessel enhancement', 'Local segmentation editor', 'Vessel section explorer', 'Centerline branch editor', 'Tear contour editor'}
    a.selectbox[0].set_value('Vessel section explorer').run()
    assert not a.exception and len(a.text_input)==1 and not a.button
    a.checkbox(key='vx_review').check().run()
    assert not a.exception and a.button(key='vx_load').label=='Load section profile'
    a.selectbox[0].set_value('Prepare 3D FSI').run()
    assert len(a.text_input)==3 and not a.exception
    a.button[0].click().run()
    assert a.error and 'review' in a.error[0].value.lower()


@pytest.mark.skipif(os.environ.get('EONMEDIMAGE_GUI')!='1',reason='requires Streamlit runtime')
def test_streamlit_cpr_review_gate(tmp_path):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import eonmedimage.workbench as workbench
    a=AppTest.from_file(str(Path(workbench.__file__).with_name('workbench_app.py'))).run()
    a.selectbox[0].set_value('CPR preview').run()
    assert not a.exception and len(a.text_input)==1 and len(a.checkbox)==1
    assert a.text_input[0].label=='Local CPR NPZ path'
    a.text_input[0].set_value(str(tmp_path/'missing.npz')).run()
    assert not a.exception and not a.error
    a.checkbox[0].set_value(True).run()
    assert not a.exception and a.error and 'Invalid CPR archive' in a.error[0].value


@pytest.mark.skipif(os.environ.get('EONMEDIMAGE_GUI')!='1',reason='requires Streamlit runtime')
def test_streamlit_mpr_review_and_linked_views(tmp_path):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import eonmedimage.workbench as workbench
    from eonmedimage.core.image import ImageVolume
    from eonmedimage.io.volume import write_volume
    image=tmp_path/'image.npz'
    write_volume(ImageVolume(np.arange(125,dtype=float).reshape(5,5,5)),image)
    a=AppTest.from_file(str(Path(workbench.__file__).with_name('workbench_app.py')),
                        default_timeout=20).run()
    a.selectbox[0].set_value('Linked MPR viewer').run()
    assert not a.exception and len(a.text_input)==2 and len(a.checkbox)==1
    a.text_input[0].set_value(str(image)).run()
    assert not a.exception and not a.error and len(a.slider)==0
    a.checkbox[0].set_value(True).run()
    assert not a.exception and not a.error and len(a.slider)==2
    assert len(a.selectbox)==2 and list(a.selectbox[1].options)==['axial','coronal','sagittal']
    a.number_input(key='mpr_width').set_value(1.).run()
    assert not a.exception and not a.error and a.slider[0].max==2


@pytest.mark.skipif(os.environ.get('EONMEDIMAGE_GUI')!='1',reason='requires Streamlit runtime')
def test_streamlit_local_label_session(tmp_path):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import eonmedimage.workbench as workbench
    from eonmedimage.core.image import ImageVolume
    from eonmedimage.io.volume import write_volume
    labels=tmp_path/'labels.npz'; image=tmp_path/'image.npz'
    write_volume(ImageVolume(np.zeros((5,5,5),np.uint8),kind='label'),labels)
    write_volume(ImageVolume(np.zeros((5,5,5),float)),image)
    a=AppTest.from_file(str(Path(workbench.__file__).with_name('workbench_app.py')),
                        default_timeout=20).run()
    a.selectbox[0].set_value('Local segmentation editor').run()
    assert not a.exception and not a.button
    a.text_input(key='le_source').set_value(str(labels)).run()
    a.text_input(key='le_image').set_value(str(image)).run()
    a.checkbox(key='le_review').set_value(True).run()
    a.button(key='le_load').click().run()
    assert not a.exception and not a.error
    a.button(key='le_apply').click().run()
    assert not a.exception and not a.error
    assert a.session_state['medimg_label_session'][2].can_undo
    a.button(key='le_undo').click().run()
    assert not a.exception and not a.error
    assert a.session_state['medimg_label_session'][2].can_redo
    a.button(key='le_redo').click().run()
    assert not a.exception and not a.error
    p=tmp_path/'proposal.npz'
    a.text_input(key='le_output').set_value(str(p)).run()
    a.button(key='le_save').click().run()
    assert not a.exception and not a.error and p.is_file()
    from eonmedimage.label_editor import verify_files
    assert verify_files(labels,p)['net_changed_voxels']==7
    a.checkbox(key='le_review').set_value(False).run()
    assert not a.exception and not a.button
    a.checkbox(key='le_review').set_value(True).run()
    a.text_input(key='le_restore').set_value(str(p)).run()
    a.button(key='le_resume').click().run()
    assert not a.exception and not a.error
    assert a.session_state['medimg_label_session'][2].report()['net_changed_voxels']==7
    a.button(key='le_undo').click().run()
    assert not a.exception and not a.error
    assert a.session_state['medimg_label_session'][2].report()['net_changed_voxels']==0
