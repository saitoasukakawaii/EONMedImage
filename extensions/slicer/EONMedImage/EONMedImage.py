"""Scripted Slicer bridge: transfer oriented scalar volumes via NRRD to headless CLI.
Install eonmedimage in a separate Python environment; configure its executable.
"""
import subprocess
import tempfile
from pathlib import Path
import slicer
from slicer.ScriptedLoadableModule import ScriptedLoadableModule, ScriptedLoadableModuleWidget
import qt
import vtk
import numpy as np


def segment_volume(node,executable,low,high,*,timeout=300):
    """Execute headless CLI in the startup environment and verify MRML geometry."""
    if node is None or node.GetParentTransformNode() is not None:
        raise ValueError('Select a volume without a parent transform.')
    label=None; seg=None
    try:
        with tempfile.TemporaryDirectory(prefix='eonmedimage-') as d:
            src=Path(d)/'volume.nrrd'; out=Path(d)/'mask.nrrd'
            if not slicer.util.saveNode(node,str(src)): raise RuntimeError('volume export failed')
            env=slicer.util.startupEnvironment()
            subprocess.run([executable,'segment',str(src),str(out),'--low',str(low),'--high',str(high)],
                           env=env,check=True,timeout=timeout,capture_output=True)
            label=slicer.util.loadLabelVolume(str(out),{'show':False})
            if label is None: raise RuntimeError('mask import failed')
            a=vtk.vtkMatrix4x4(); b=vtk.vtkMatrix4x4()
            node.GetIJKToRASMatrix(a); label.GetIJKToRASMatrix(b)
            if node.GetImageData().GetDimensions()!=label.GetImageData().GetDimensions() or not np.allclose(
                slicer.util.arrayFromVTKMatrix(a),slicer.util.arrayFromVTKMatrix(b),rtol=0,atol=1e-5):
                raise RuntimeError('IJK-to-RAS round trip differs')
            vox=slicer.util.arrayFromVolume(label)
            if not np.isin(vox,[0,1]).all() or not vox.any(): raise ValueError('nonempty binary label required')
            seg=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLSegmentationNode','EONMedImage result')
            seg.CreateDefaultDisplayNodes(); seg.SetReferenceImageGeometryParameterFromVolumeNode(node)
            if not slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(label,seg):
                raise RuntimeError('segmentation import failed')
            return seg
    except Exception:
        if seg is not None: slicer.mrmlScene.RemoveNode(seg)
        raise
    finally:
        if label is not None: slicer.mrmlScene.RemoveNode(label)


def _external_ai(python,args,timeout=300):
    exe=Path(python)
    if not exe.is_file(): raise ValueError("Select the absolute external Python executable.")
    # Output and errors remain local; avoid showing identifying paths in the GUI.
    p=subprocess.run([str(exe),"-m","eonmedimage.ai_pipeline",*map(str,args)],
                     env=slicer.util.startupEnvironment(),capture_output=True,text=True,timeout=timeout)
    if p.returncode: raise RuntimeError("EONMedImage AI command failed: "+str(p.returncode))
    import json
    return json.loads(p.stdout)

def _check_volume(node):
    if node is None or node.GetParentTransformNode() is not None or node.GetImageData() is None:
        raise ValueError("Select an untransformed scalar volume.")

def _same_geometry(a,b):
    m,n=vtk.vtkMatrix4x4(),vtk.vtkMatrix4x4()
    a.GetIJKToRASMatrix(m); b.GetIJKToRASMatrix(n)
    return a.GetImageData().GetDimensions()==b.GetImageData().GetDimensions() and np.allclose(
        slicer.util.arrayFromVTKMatrix(m),slicer.util.arrayFromVTKMatrix(n),rtol=0,atol=1e-5)

def import_ai_evidence(node,python,evidence,*,timeout=300):
    """Import explicit numeric labels as separate editable Slicer segments.

    The headless exporter independently verifies the evidence and exact source
    image fingerprint. No label names or anatomy are inferred by this bridge.
    """
    _check_volume(node); label=None; seg=None
    try:
        with tempfile.TemporaryDirectory(prefix="eon-ai-review-") as d:
            src,out=Path(d)/"source.nrrd",Path(d)/"labels.nrrd"
            if not slicer.util.saveNode(node,str(src)): raise RuntimeError("volume export failed")
            info=_external_ai(python,["export-labels",evidence,src,out],timeout)
            label=slicer.util.loadLabelVolume(str(out),{"show":False})
            if label is None or not _same_geometry(node,label):
                raise ValueError("label geometry differs")
            vox=slicer.util.arrayFromVolume(label)
            ids=info["labels"]
            if any(type(i)is not int or not 0<i<=2147483647 for i in ids) or not np.isin(vox,[0,*ids]).all() or not vox.any():
                raise ValueError("unsupported labels")
            seg=slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode","EONMedImage AI candidate")
            seg.CreateDefaultDisplayNodes()
            seg.SetReferenceImageGeometryParameterFromVolumeNode(node)
            seg.SetAttribute("EONMedImage.Evidence",str(Path(evidence).absolute()))
            import json
            seg.SetAttribute("EONMedImage.Labels",json.dumps(ids))
            for i in ids:
                sid=seg.GetSegmentation().AddEmptySegment(f"EON_LABEL_{i}",f"Label {i}")
                mask=(vox==i).astype(np.uint8)
                if mask.any():
                    slicer.util.updateSegmentBinaryLabelmapFromArray(mask,seg,sid,node)
            return seg
    except Exception:
        if seg is not None: slicer.mrmlScene.RemoveNode(seg)
        raise
    finally:
        if label is not None: slicer.mrmlScene.RemoveNode(label)

def predict_ai(node,python,model_config,evidence,device,*,timeout=3600):
    """Run an explicit trusted local model in a separate interpreter."""
    _check_volume(node)
    with tempfile.TemporaryDirectory(prefix="eon-ai-infer-") as d:
        src=Path(d)/"source.nrrd"
        if not slicer.util.saveNode(node,str(src)): raise RuntimeError("volume export failed")
        _external_ai(python,["predict",src,model_config,evidence,"--device",device],timeout)
    return import_ai_evidence(node,python,evidence,timeout=timeout)

def commit_ai_review(node,seg,python,evidence,destination,*,approved,timeout=300):
    """Export non-overlapping edited segments, then independently replay edits."""
    _check_volume(node)
    if approved is not True or seg is None or seg.GetParentTransformNode() is not None:
        raise ValueError("Explicit operator approval and untransformed segmentation required.")
    if seg.GetAttribute("EONMedImage.Evidence")!=str(Path(evidence).absolute()):
        raise ValueError("segmentation does not belong to the selected evidence")
    label=None
    try:
        with tempfile.TemporaryDirectory(prefix="eon-ai-edit-") as d:
            src,original,out=(Path(d)/n for n in ("source.nrrd","original.nrrd","corrected.nrrd"))
            if not slicer.util.saveNode(node,str(src)): raise RuntimeError("volume export failed")
            info=_external_ai(python,["export-labels",evidence,src,original],timeout)
            ids=info["labels"]; declared={f"EON_LABEL_{i}":i for i in ids}
            shape=slicer.util.arrayFromVolume(node).shape
            vox=np.zeros(shape,np.uint32)
            segments=seg.GetSegmentation()
            for j in range(segments.GetNumberOfSegments()):
                sid=segments.GetNthSegmentID(j)
                if sid not in declared: raise ValueError("unmapped added segment; use declared numeric labels")
                segment=segments.GetSegment(sid)
                representation=segment.GetRepresentation("Binary labelmap")
                if representation is None or representation.GetNumberOfPoints()==0:
                    continue
                mask=slicer.util.arrayFromSegmentBinaryLabelmap(seg,sid,node)
                if mask is None or mask.shape!=shape or not np.isin(mask,[0,1]).all():
                    raise ValueError("invalid corrected segment")
                mask=mask.astype(bool)
                if np.any((vox!=0)&mask): raise ValueError("overlapping edits must be resolved explicitly")
                vox[mask]=declared[sid]
            label=slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode","Local corrected label map")
            slicer.util.updateVolumeFromArray(label,vox)
            m=vtk.vtkMatrix4x4(); node.GetIJKToRASMatrix(m); label.SetIJKToRASMatrix(m)
            if not slicer.util.saveNode(label,str(out)): raise RuntimeError("corrected label export failed")
            _external_ai(python,["review-existing",evidence,out,destination,"--approve"],timeout)
            return _external_ai(python,["check-review-chain",evidence,destination],timeout)
    finally:
        if label is not None: slicer.mrmlScene.RemoveNode(label)


class EONMedImage(ScriptedLoadableModule):
    def __init__(self,parent):
        super().__init__(parent); parent.title='EONMedImage'; parent.categories=['Vascular']; parent.dependencies=[]; parent.contributors=['EONMedImage contributors']; parent.helpText='Research-only threshold and explicit local AI segmentation with reviewed evidence.'


class EONMedImageWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.selector=slicer.qMRMLNodeComboBox(); self.selector.nodeTypes=['vtkMRMLScalarVolumeNode']; self.selector.setMRMLScene(slicer.mrmlScene); self.layout.addWidget(self.selector)
        self.exe=qt.QLineEdit('eonmedimage'); self.layout.addWidget(self.exe)
        self.low=qt.QDoubleSpinBox(); self.low.setRange(-10000,10000); self.low.setValue(200); self.layout.addWidget(self.low)
        self.high=qt.QDoubleSpinBox(); self.high.setRange(-10000,10000); self.high.setValue(400); self.layout.addWidget(self.high)
        self.run=qt.QPushButton('Segment selected volume (research)'); self.layout.addWidget(self.run); self.run.clicked.connect(self.onRun)
        self.aiPython=qt.QLineEdit(""); self.aiPython.placeholderText="Absolute external Python executable"; self.layout.addWidget(self.aiPython)
        self.aiSpec=qt.QLineEdit(""); self.aiSpec.placeholderText="Trusted local model JSON"; self.layout.addWidget(self.aiSpec)
        self.aiEvidence=qt.QLineEdit(""); self.aiEvidence.placeholderText="Local evidence directory"; self.layout.addWidget(self.aiEvidence)
        self.aiReviewed=qt.QLineEdit(""); self.aiReviewed.placeholderText="New reviewed evidence directory"; self.layout.addWidget(self.aiReviewed)
        self.aiDevice=qt.QLineEdit("cpu"); self.layout.addWidget(self.aiDevice)
        self.aiSeg=slicer.qMRMLNodeComboBox(); self.aiSeg.nodeTypes=["vtkMRMLSegmentationNode"]; self.aiSeg.setMRMLScene(slicer.mrmlScene); self.layout.addWidget(self.aiSeg)
        self.aiPredict=qt.QPushButton("Run configured AI model (local research)"); self.layout.addWidget(self.aiPredict); self.aiPredict.clicked.connect(self.onAIPredict)
        self.aiLoad=qt.QPushButton("Load existing AI candidate"); self.layout.addWidget(self.aiLoad); self.aiLoad.clicked.connect(self.onAILoad)
        self.aiEdit=qt.QPushButton("Open Segment Editor"); self.layout.addWidget(self.aiEdit); self.aiEdit.clicked.connect(self.onAIEdit)
        self.aiReview=qt.QPushButton("Approve edited labels and save new evidence"); self.layout.addWidget(self.aiReview); self.aiReview.clicked.connect(self.onAIReview)
        self.layout.addStretch(1)

    def onRun(self):
        self.run.setEnabled(False)
        try:
            segment_volume(self.selector.currentNode(),self.exe.text,self.low.value,self.high.value)
        except Exception as exc:
            slicer.util.errorDisplay(f'EONMedImage failed: {type(exc).__name__}. Inspect local configuration.')
        finally:
            self.run.setEnabled(True)


    def _aiAction(self,fn):
        buttons=(self.aiPredict,self.aiLoad,self.aiEdit,self.aiReview)
        for b in buttons: b.setEnabled(False)
        try: return fn()
        except Exception as exc:
            slicer.util.errorDisplay("EONMedImage AI failed: "+type(exc).__name__+". Inspect local configuration and evidence.")
        finally:
            for b in buttons: b.setEnabled(True)

    def onAIPredict(self):
        def run():
            if not self.aiPython.text or not self.aiSpec.text or not self.aiEvidence.text:
                raise ValueError("explicit local configuration required")
            seg=predict_ai(self.selector.currentNode(),self.aiPython.text,self.aiSpec.text,self.aiEvidence.text,self.aiDevice.text)
            self.aiSeg.setCurrentNode(seg)
        self._aiAction(run)

    def onAILoad(self):
        def run():
            if not self.aiPython.text or not self.aiEvidence.text: raise ValueError("explicit local evidence required")
            seg=import_ai_evidence(self.selector.currentNode(),self.aiPython.text,self.aiEvidence.text)
            self.aiSeg.setCurrentNode(seg)
        self._aiAction(run)

    def onAIEdit(self):
        def run():
            node=self.selector.currentNode(); seg=self.aiSeg.currentNode()
            _check_volume(node)
            if seg is None: raise ValueError("choose candidate segmentation")
            slicer.util.selectModule("SegmentEditor")
            editor=slicer.modules.segmenteditor.widgetRepresentation().self().editor
            editor.setSegmentationNode(seg); editor.setSourceVolumeNode(node)
        self._aiAction(run)

    def onAIReview(self):
        def run():
            if not self.aiPython.text or not self.aiEvidence.text or not self.aiReviewed.text:
                raise ValueError("explicit local evidence and new destination required")
            if not slicer.util.confirmYesNoDisplay("Have you reviewed all label assignments and geometry? This acknowledges research review, not clinical validation."):
                return
            commit_ai_review(self.selector.currentNode(),self.aiSeg.currentNode(),self.aiPython.text,self.aiEvidence.text,self.aiReviewed.text,approved=True)
            slicer.util.infoDisplay("Reviewed local evidence saved and edit chain checked.")
        self._aiAction(run)
