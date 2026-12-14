import json
import numpy as np

from eonmedimage.cli import main
from eonmedimage.io.volume import write_volume
from eonmedimage.workbench import command
from test_cpr import phantom


def test_cpr_cli_workbench_dispatch(tmp_path):
    image,path,overlay=phantom()
    write_volume(image,tmp_path/'image.npz')
    write_volume(overlay,tmp_path/'labels.npz')
    (tmp_path/'paths.json').write_text(json.dumps({'coordinate_system':'LPS','units':'mm',
        'paths':[{'points':path.points.tolist()}]}),encoding='utf-8')
    spec=tmp_path/'spec.json';out=tmp_path/'cpr.npz'
    spec.write_text(json.dumps({'image':'image.npz','overlay':'labels.npz','paths':'paths.json',
        'path_index':0,'half_width_mm':2,'sample_step_mm':.5,'station_step_mm':1.,
        'angles_deg':[0,90],'reviewed':True}),encoding='utf-8')
    args=command('Curved planar reformat (CPR)',[str(spec),str(out)])
    assert args[1:4]==['-m','eonmedimage','cpr']
    assert main(args[3:])==0
    with np.load(out,allow_pickle=False) as z:
        assert z['intensity'].shape[0]==2
        assert z['valid'].all()
        assert z['overlay'].dtype==np.uint64
    assert main(args[3:])==2
