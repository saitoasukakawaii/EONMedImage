"""Real Slicer DICOM import and RAS verification for synthetic files only."""
import os
from pathlib import Path
import subprocess
import tempfile
import traceback

import numpy as np
import slicer
import vtk
from DICOMLib import DICOMUtils


def check_grid(node):
    matrix = vtk.vtkMatrix4x4()
    node.GetIJKToRASMatrix(matrix)
    np.testing.assert_allclose(slicer.util.arrayFromVTKMatrix(matrix),
        [[0,.6,0,-10],[-.9,0,0,4],[0,0,2,7],[0,0,0,1]], atol=1e-5, rtol=0)


def load_one(uid, class_name):
    # The SEG reader creates and removes intermediate label maps during import.
    ids = DICOMUtils.loadSeriesByUID([uid])
    live = [slicer.mrmlScene.GetNodeByID(i) for i in ids]
    result, = [node for node in live if node is not None and node.IsA(class_name)]
    return result


def check_import(root):
    expected = np.zeros((5,7,9), np.uint16)
    expected[:2,2:5,1:4] = 300
    expected[3:,1:3,6:8] = 7
    for suffix in ("nrrd", "nii.gz"):
        node = slicer.util.loadLabelVolume(str(root / "bundle" / ("volume." + suffix)))
        check_grid(node)
        np.testing.assert_array_equal(slicer.util.arrayFromVolume(node), expected)
        slicer.mrmlScene.RemoveNode(node)
    with DICOMUtils.TemporaryDICOMDatabase() as db:
        DICOMUtils.importDicom(str(root / "dicom"), db)
        patient, = db.patients()
        study, = db.studiesForPatient(patient)
        series = db.seriesForStudy(study)
        if len(series) != 2:
            raise ValueError("expected source and SEG series")
        nodes = {}
        for uid in series:
            files = db.filesForSeries(uid)
            nodes[db.fileValue(files[0], "0008,0060")] = uid
        ct = load_one(nodes["CT"], "vtkMRMLScalarVolumeNode")
        check_grid(ct)
        np.testing.assert_array_equal(slicer.util.arrayFromVolume(ct),
                                      np.broadcast_to(np.arange(100,105)[:,None,None], expected.shape))
        seg = load_one(nodes["SEG"], "vtkMRMLSegmentationNode")
        role = seg.GetReferenceImageGeometryReferenceRole()
        if seg.GetNodeReferenceID(role) != ct.GetID():
            raise ValueError("SEG did not retain its CT geometry reference")
        segments = seg.GetSegmentation()
        if segments.GetNumberOfSegments() != 2:
            raise ValueError("unexpected segment count")
        for value in (300, 7):
            sid = segments.GetSegmentIdBySegmentName(f"Region {value}")
            if not sid:
                raise ValueError("lost segment label")
            actual = slicer.util.arrayFromSegmentBinaryLabelmap(seg, sid, ct)
            np.testing.assert_array_equal(actual, expected == value)
        for node in (seg, ct):
            slicer.mrmlScene.RemoveNode(node)


def run_exchange(external):
    with tempfile.TemporaryDirectory(prefix="eon-viewer-") as tmp:
        root = Path(tmp) / "fixture"
        repo = Path(__file__).resolve().parents[2]
        subprocess.run([external, "-m", "scripts.viewer_fixture", str(root)],
                       cwd=str(repo), env=slicer.util.startupEnvironment(), check=True, timeout=120)
        check_import(root)
    print("SLICER_EXCHANGE_PASS", slicer.app.applicationVersion, flush=True)


if __name__ == "__main__":
    try:
        run_exchange(os.environ["EONMEDIMAGE_PYTHON"])
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
