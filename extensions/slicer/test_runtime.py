"""Run inside actual Slicer, with an external EONMedImage executable."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import vtk
import slicer


def run():
    path=Path(__file__).resolve().parent/'EONMedImage'/'EONMedImage.py'
    spec=importlib.util.spec_from_file_location('eonmedimage_bridge',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    node=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLScalarVolumeNode','Synthetic oriented test')
    a=np.zeros((9,8,7),np.int16); a[2:7,1:5,3:6]=300
    slicer.util.updateVolumeFromArray(node,a)
    m=vtk.vtkMatrix4x4()
    matrix=np.array([[0.,-.8,0.,12.],[.6,0.,0.,-23.],[0.,0.,1.4,4.],[0.,0.,0.,1.]])
    m.DeepCopy(matrix.ravel())
    node.SetIJKToRASMatrix(m)
    seg=module.segment_volume(node,os.environ['EONMEDIMAGE_EXE'],200,400)
    assert seg.GetSegmentation().GetNumberOfSegments()==1
    sid=seg.GetSegmentation().GetNthSegmentID(0)
    result=slicer.util.arrayFromSegmentBinaryLabelmap(seg,sid,node)
    np.testing.assert_array_equal(result,a>0)
    transform=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLinearTransformNode')
    node.SetAndObserveTransformNodeID(transform.GetID())
    try:
        module.segment_volume(node,os.environ['EONMEDIMAGE_EXE'],200,400)
    except ValueError:
        pass
    else:
        raise AssertionError('parent transform should be rejected')
    print('SLICER_ROUNDTRIP_PASS',slicer.app.applicationVersion,flush=True)


try:
    run()
except Exception:
    traceback.print_exc()
    slicer.util.exit(1)
else:
    slicer.util.exit(0)
