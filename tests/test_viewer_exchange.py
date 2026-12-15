"""Real ParaView integration when installed, including corruption controls."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_pvpython_exchange(tmp_path):
    pvpython = shutil.which("pvpython")
    if not pvpython:
        pytest.skip("external ParaView pvpython not installed")
    pytest.importorskip("highdicom")
    pytest.importorskip("SimpleITK")
    vtk = pytest.importorskip("vtk")
    from scripts.viewer_fixture import generate

    root = tmp_path / "viewer"
    generate(root, vti=True)
    source = root / "bundle" / "volume.vti"
    script = Path(__file__).resolve().parents[1] / "scripts" / "paraview_exchange.py"

    def run(path):
        result = subprocess.run([pvpython, str(script), str(path)], timeout=90,
                                capture_output=True, text=True)
        return result.returncode, result.stdout + result.stderr

    status, log = run(source)
    assert status == 0 and "PARAVIEW_EXCHANGE_PASS" in log, log
    for reason in ("label mismatch", "LPS mismatch"):
        reader = vtk.vtkXMLImageDataReader()
        reader.SetFileName(str(source))
        reader.Update()
        image = reader.GetOutput()
        if reason == "label mismatch":
            image.GetPointData().GetScalars().SetTuple1(0, 300)
        else:
            image.SetOrigin(11, -4, 7)
        altered = tmp_path / "altered.vti"
        writer = vtk.vtkXMLImageDataWriter()
        writer.SetInputData(image)
        writer.SetFileName(str(altered))
        assert writer.Write() == 1
        status, log = run(altered)
        assert status != 0 and reason in log and "PARAVIEW_EXCHANGE_PASS" not in log, log
