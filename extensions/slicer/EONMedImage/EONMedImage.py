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


class EONMedImage(ScriptedLoadableModule):
    def __init__(self,parent):
        super().__init__(parent); parent.title='EONMedImage'; parent.categories=['Vascular']; parent.dependencies=[]; parent.contributors=['EONMedImage contributors']; parent.helpText='Research-only threshold segmentation using a local headless EONMedImage executable.'


class EONMedImageWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.selector=slicer.qMRMLNodeComboBox(); self.selector.nodeTypes=['vtkMRMLScalarVolumeNode']; self.selector.setMRMLScene(slicer.mrmlScene); self.layout.addWidget(self.selector)
        self.exe=qt.QLineEdit('eonmedimage'); self.layout.addWidget(self.exe)
        self.low=qt.QDoubleSpinBox(); self.low.setRange(-10000,10000); self.low.setValue(200); self.layout.addWidget(self.low)
        self.high=qt.QDoubleSpinBox(); self.high.setRange(-10000,10000); self.high.setValue(400); self.layout.addWidget(self.high)
        self.run=qt.QPushButton('Segment selected volume (research)'); self.layout.addWidget(self.run); self.run.clicked.connect(self.onRun)
        self.layout.addStretch(1)

    def onRun(self):
        self.run.setEnabled(False)
        try:
            segment_volume(self.selector.currentNode(),self.exe.text,self.low.value,self.high.value)
        except Exception as exc:
            slicer.util.errorDisplay(f'EONMedImage failed: {type(exc).__name__}. Inspect local configuration.')
        finally:
            self.run.setEnabled(True)
