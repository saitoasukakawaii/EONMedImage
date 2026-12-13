"""Scripted Slicer bridge: transfer oriented scalar volumes via NRRD to headless CLI.
Install eonmedimage in a separate Python environment; configure its executable.
"""
import subprocess
import tempfile
from pathlib import Path
import slicer
from slicer.ScriptedLoadableModule import ScriptedLoadableModule, ScriptedLoadableModuleWidget
import qt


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
        node=self.selector.currentNode()
        if node is None or node.GetParentTransformNode() is not None:
            slicer.util.errorDisplay('Select a volume without a parent transform. Harden or explicitly resample transforms first.'); return
        label=None
        try:
            with tempfile.TemporaryDirectory(prefix='eonmedimage-') as d:
                src=Path(d)/'volume.nrrd'; out=Path(d)/'mask.nrrd'
                if not slicer.util.saveNode(node,str(src)): raise RuntimeError('volume export failed')
                subprocess.run([self.exe.text,'segment',str(src),str(out),'--low',str(self.low.value),'--high',str(self.high.value)],check=True,timeout=300,capture_output=True)
                label=slicer.util.loadLabelVolume(str(out))
                if label is None: raise RuntimeError('mask import failed')
                seg=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLSegmentationNode','EONMedImage result'); seg.CreateDefaultDisplayNodes(); seg.SetReferenceImageGeometryParameterFromVolumeNode(node)
                if not slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(label,seg):
                    slicer.mrmlScene.RemoveNode(seg); raise RuntimeError('segmentation import failed')
        except Exception as exc:
            slicer.util.errorDisplay(f'EONMedImage failed: {type(exc).__name__}. Inspect local configuration.')
        finally:
            if label is not None: slicer.mrmlScene.RemoveNode(label)
