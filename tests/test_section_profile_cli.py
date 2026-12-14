"""Exercise the installed CLI and the local workbench command contract."""
import json

import numpy as np

from eonmedimage.cli import main
from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.workbench import command


def test_section_profile_cli_workbench(tmp_path):
    shape=(21,21,11)
    tl=np.zeros(shape,bool); tl[6:9,9:12,:]=True
    fl=np.zeros(shape,bool); fl[12:15,9:12,:]=True
    spatial=Spatial()
    for k,data in (('tl',tl),('fl',fl)):
        write_volume(ImageVolume(data,spatial,'mask'),tmp_path/(k+'.npz'))
    (tmp_path/'paths.json').write_text(json.dumps({
        'coordinate_system':'LPS','units':'mm',
        'paths':[{'points':[[10,10,2],[10,10,8]]}]}),encoding='utf-8')
    spec=tmp_path/'spec.json'; out=tmp_path/'out.json'
    spec.write_text(json.dumps({'masks':{'true_lumen':'tl.npz','false_lumen':'fl.npz'},
        'paths':'paths.json','path_index':0,'half_width_mm':8,'sample_step_mm':1,'reviewed':True}),encoding='utf-8')
    args=command('Dissection section profile',[str(spec),str(out)])
    assert args[1:4]==['-m','eonmedimage','section-profile']
    assert main(args[3:])==0
    report=json.loads(out.read_text(encoding='utf-8'))
    assert len(report['stations'])==2
    for row in report['stations']:
        assert row['status']=='ok'
        assert row['measurements']['labelled_lumen_area_mm2']==18
        assert row['measurements']['true_lumen_fraction_of_labelled_lumina']==.5
    assert main(args[3:])==2
