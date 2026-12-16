"""Cross-read the standalone SDK outputs and feed a Python VTP back into C++."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from vtkmodules.vtkIOXML import vtkXMLPolyDataReader

from eonmedimage import Spatial
from eonmedimage.io.surface_exchange import _vtp, tagged_surface
from eonmedimage.io.volume import read_volume
from eonmedimage.reconstruction import Surface


directory = Path(sys.argv[1]).resolve()
grid = Spatial([12,-8,30],[.5,.75,2],[[0,-1,0],[1,0,0],[0,0,-1]])
for name in ("bridge.mha","bridge.nrrd","bridge.nii.gz"):
    image = read_volume(directory/name)
    assert image.spatial.same(grid) and image.data.dtype==np.int16
    np.testing.assert_array_equal(image.data,np.arange(60).reshape(3,4,5)-24)

expected = Surface([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2],[0,2,3]])
reader = vtkXMLPolyDataReader()
reader.SetFileName(str(directory/"bridge.vtp"))
reader.Update()
mesh,labels,regions = tagged_surface(reader.GetOutput())
np.testing.assert_array_equal(mesh.points,expected.points)
np.testing.assert_array_equal(mesh.faces,expected.faces)
np.testing.assert_array_equal(labels,np.full(2,2**63+17,np.uint64))
np.testing.assert_array_equal(regions,[0,3])
path = directory/"python.vtp"
path.write_bytes(_vtp(expected,2**63+17,face_ids=[0,3])[0])
subprocess.run([directory/"bridge_test",path],cwd=directory,check=True)
