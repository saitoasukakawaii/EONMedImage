"""Check startup in clean interpreters, independent of pytest collection order."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from eonmedimage import ImageVolume, __version__
from eonmedimage.io.volume import write_volume


_PROBE = """
import runpy, sys
before = set(sys.modules)
try:
    runpy.run_module('eonmedimage', run_name='__main__')
except SystemExit as exc:
    if exc.code != 0:
        raise
unexpected = (set(sys.modules) - before).intersection({
    'scipy', 'skimage', 'vtk', 'vtkmodules', 'streamlit', 'plotly', 'SimpleITK', 'pydicom',
    '_eonmed_native', 'eonmedimage.backend', 'eonmedimage.reconstruction',
    'eonmedimage.exchange.bundle', 'eonmedimage.vascular.paths', 'eonmedimage.segmentation',
})
if unexpected:
    raise RuntimeError(sorted(unexpected))
"""


@pytest.mark.parametrize("command", ["--version", "--help", "inspect"])
def test_lightweight_cli_commands(command, tmp_path):
    args = [sys.executable, "-B", "-c", _PROBE, command]
    if command == "inspect":
        source = tmp_path/"sample.npz"
        write_volume(ImageVolume(np.arange(24).reshape(2, 3, 4)), source)
        args.append(str(source))
    proc = subprocess.run(args, env=dict(os.environ, EONMEDIMAGE_BACKEND="python"),
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    if command == "--version":
        assert proc.stdout.strip() == __version__
    elif command == "--help":
        assert "vessel-enhance" in proc.stdout
    else:
        info = json.loads(proc.stdout)
        assert info["shape"] == [2, 3, 4] and info["range"] == [0, 23]
