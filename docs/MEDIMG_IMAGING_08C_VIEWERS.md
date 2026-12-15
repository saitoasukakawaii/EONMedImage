# Synthetic viewer interoperability

Run from the repository root in a clean test session. The fixture contains five reversed-filename CT slices, 9 × 7 pixels each, rotated in-plane with 0.9 × 0.6 × 2 mm spacing. Labels 300 and 7 occupy 18 and 8 voxels with an empty middle slice. SEG numbers 1 and 2 map to the original regions by name. The readers use explicit expected arrays and coordinates independent of the export manifest.

## 3D Slicer

Use a fresh Slicer process with the DICOM segmentation plugin and dcmqi available. The Slicer executable must be on PATH or replaced with its full path. On a headless Linux runner use xvfb-run -a before Slicer.

```sh
python -m pip install '.[medical]'
export EONMEDIMAGE_PYTHON="$(command -v python)"
Slicer --no-splash --no-main-window --testing --python-script "$PWD/extensions/slicer/viewer_exchange.py"
```

Expect exit code zero and `SLICER_EXCHANGE_PASS`. The runtime suite also invokes this check. Slicer opens NRRD and NIfTI as label volumes, checks IJK-to-RAS matrices and voxel arrays, imports CT and SEG into a temporary DICOM database, and loads both through its DICOM plugins. The final segmentation must reference the loaded CT node. Each named segment is sampled on that CT grid and compared to its expected mask. The CT slice values must increase from 100 through 104.

## ParaView

Use ParaView's pvpython on PATH. The standalone commands leave a synthetic bundle for inspection in a new directory.

```sh
python -m pip install '.[all,test]'
python -m scripts.viewer_fixture viewer-data --vti
pvpython scripts/paraview_exchange.py "$PWD/viewer-data/bundle/volume.vti"
python -m pytest -q -rs tests/test_viewer_exchange.py
```

Expect `PARAVIEW_EXCHANGE_PASS` and a passing test. The test skips when pvpython or dependencies are unavailable. It checks that modifying a label or shifting the origin by 1 mm fails. The ParaView reader verifies point scalars, field metadata and all 315 LPS positions. Point (i,j,k) must map to (10 − 0.6j, −4 + 0.9i, 7 + 2k) mm.

This fixture was exercised with Slicer 5.12.4 and ParaView 5.13.2 on Linux. It covers data import, not rendering quality, arbitrary DICOM profiles, patient studies or clinical validation.
