import json
import numpy as np
import pytest
from eonmedimage.cli import main
from eonmedimage.io.volume import read_volume


def test_cli_phantom_segment_bundle(tmp_path):
    pytest.importorskip('vtkmodules')
    d=tmp_path/'phantom'; assert main(['phantom',str(d)])==0
    m=tmp_path/'mask.npz'; assert main(['segment',str(d/'image.npz'),str(m),'--low','200','--high','400'])==0
    np.testing.assert_array_equal(read_volume(m,'mask').data,read_volume(d/'reference_mask.npz','mask').data)
    from pathlib import Path
    spec=Path(__file__).resolve().parents[1]/'examples/tube_ports.json'
    bundle=tmp_path/'bundle'; assert main(['bundle',str(m),str(spec),str(bundle)])==0
    assert main(['check',str(bundle)])==0
    assert (bundle/'geometry/lumen.vtp').is_file()
    recipe=json.loads((bundle/'eonmesh.json').read_text())
    assert recipe['units']=='mm' and {x['tag'] for x in recipe['geometry']['ports']}=={1,2}
    assert main(['bundle',str(m),str(spec),str(bundle)])==2
