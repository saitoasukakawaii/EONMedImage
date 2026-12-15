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
    # Real Slicer MRML roundtrip for two numeric AI labels and a manual edit.
    import tempfile,subprocess,json
    external=os.environ.get("EONMEDIMAGE_PYTHON",str(Path(os.environ["EONMEDIMAGE_EXE"]).with_name("python")))
    with tempfile.TemporaryDirectory(prefix="eon-slicer-ai-") as tmp:
        root=Path(tmp); src=root/"source.nrrd"; pred=root/"prediction.nrrd"
        evidence=root/"evidence"; reviewed=root/"reviewed"
        assert slicer.util.saveNode(node,str(src))
        labels=np.zeros(a.shape,np.uint32); labels[2:4,1:5,3:6]=1; labels[4:7,1:5,3:6]=2
        label=slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode","Synthetic AI labels")
        slicer.util.updateVolumeFromArray(label,labels); label.SetIJKToRASMatrix(m)
        assert slicer.util.saveNode(label,str(pred)); slicer.mrmlScene.RemoveNode(label)
        command="from eonmedimage.io.volume import read_volume; from eonmedimage.ai_pipeline import ModelSpec,write_evidence; import sys; write_evidence(sys.argv[3],read_volume(sys.argv[1]),read_volume(sys.argv[2],'label'),ModelSpec('fixture','synthetic','1','a'*64,'CT_BODY',(1,2),(1,2)))"
        subprocess.run([external,"-c",command,str(src),str(pred),str(evidence)],env=slicer.util.startupEnvironment(),check=True,timeout=300)
        candidate=module.import_ai_evidence(node,external,evidence)
        assert candidate.GetSegmentation().GetNumberOfSegments()==2
        x=slicer.util.arrayFromSegmentBinaryLabelmap(candidate,"EON_LABEL_1",node)
        y=slicer.util.arrayFromSegmentBinaryLabelmap(candidate,"EON_LABEL_2",node)
        np.testing.assert_array_equal(x,labels==1); np.testing.assert_array_equal(y,labels==2)
        # Move exactly one voxel between classes, reject overlap first.
        y[2,1,3]=1
        slicer.util.updateSegmentBinaryLabelmapFromArray(y,candidate,"EON_LABEL_2",node)
        try: module.commit_ai_review(node,candidate,external,evidence,reviewed,approved=True)
        except ValueError: pass
        else: raise AssertionError("overlap must be rejected")
        x[2,1,3]=0
        slicer.util.updateSegmentBinaryLabelmapFromArray(x,candidate,"EON_LABEL_1",node)
        record=module.commit_ai_review(node,candidate,external,evidence,reviewed,approved=True)
        assert record["changed_voxels"]==1 and record["transitions"]==[{"from":1,"to":2,"voxels":1}]
        print("SLICER_AI_REVIEW_PASS",flush=True)
    transform=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLinearTransformNode')
    node.SetAndObserveTransformNodeID(transform.GetID())
    try:
        module.segment_volume(node,os.environ['EONMEDIMAGE_EXE'],200,400)
    except ValueError:
        pass
    else:
        raise AssertionError('parent transform should be rejected')
    import runpy
    viewer = runpy.run_path(str(Path(__file__).with_name('viewer_exchange.py')))
    viewer['run_exchange'](external)
    print('SLICER_ROUNDTRIP_PASS',slicer.app.applicationVersion,flush=True)


try:
    run()
except Exception:
    traceback.print_exc()
    slicer.util.exit(1)
else:
    slicer.util.exit(0)
