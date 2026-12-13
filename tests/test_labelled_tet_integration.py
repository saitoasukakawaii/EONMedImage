"""New cross-repository path; actual EONMesh generation/import and readback."""
import json
import os
import pytest
import numpy as np
from test_medimg_19_26 import mini,rules
from eonmedimage.vascular.tetmesh import tetrahedralize,smooth_interfaces,export_tet_reference

@pytest.mark.skipif(os.environ.get('EONMESH_LABELLED_TET')!='1',reason='requires new EONMesh import backend')
def test_labelled_tet_eonmesh(tmp_path):
    from eonmesh.bundle import build,check
    from eonmesh.topology import audit_bundle
    m=tetrahedralize(mini()); m,report=smooth_interfaces(m,iterations=2,max_label_volume_change=.1)
    export_tet_reference(m,rules(),tmp_path/'mesh.npz')
    recipe={'version':1,'units':'mm','geometry':{'type':'labelled_tet','path':'mesh.npz'},'quality':{'min_mean_ratio':.05}}
    path=tmp_path/'recipe.json'; path.write_text(json.dumps(recipe))
    out=tmp_path/'out'; result=build(path,out)
    assert check(out)==result and audit_bundle(out)['strict_pass']
    assert result['mode']=='fsi' and result['tetrahedra']==len(m.cells)
    assert result['interface_nodes']>0
    assert result['regions']['10']['volume']['sum']==pytest.approx(m.metrics()[0][np.isin(m.anatomy(),[1,2,5])].sum()*1e-9)
    assert (out/'fluid.msh').exists() and (out/'solid.msh').exists()
    assert (out/'interface.csv').exists()
