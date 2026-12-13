"""Opt-in actual downstream EONMesh build, not a mock or recipe-only test."""
import os
import sys
import subprocess
import numpy as np
import pytest
from eonmedimage.vascular.paths import VesselPath
from eonmedimage.vascular.contours import frames,circle,loft
from eonmedimage.exchange.bundle import export_bundle


@pytest.mark.skipif(os.environ.get('EONMESH_INTEGRATION')!='1',reason='requires pinned EONMesh and TetGen/libigl')
def test_eonmesh_build_and_check(tmp_path):
    import meshio
    s=loft(frames(VesselPath([[0,0,-2],[0,0,0],[0,0,2]])),[circle(1,24)]*3,n=24)
    ports=[{'name':'inlet','tag':1,'center_mm':[0,0,-2]},{'name':'outlet','tag':2,'center_mm':[0,0,2]}]
    bundle=export_bundle(tmp_path/'bundle',s,ports,tolerance_mm=.1,max_volume_mm3=.15)
    target=tmp_path/'mesh'
    def run(*args):
        r=subprocess.run([sys.executable,'-m','eonmesh',*map(str,args)],text=True,capture_output=True,timeout=180)
        assert r.returncode==0,r.stdout+'\n'+r.stderr
    run('inspect',bundle/'geometry/lumen.obj'); run('build',bundle/'eonmesh.json','-o',target); run('check',target)
    mesh=meshio.read(target/'fluid.msh')
    assert len(mesh.get_cells_type('tetra'))>0
    np.testing.assert_allclose([mesh.points[:,2].min(),mesh.points[:,2].max()],[-.002,.002],atol=1e-10)
    assert {1,2,3}<=set(mesh.get_cell_data('gmsh:physical','triangle'))
