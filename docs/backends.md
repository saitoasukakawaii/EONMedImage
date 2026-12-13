# Backend installation and reproducibility

| Backend | Dependency | Status |
|---|---|---|
| Array/physical image | NumPy/SciPy | local synthetic tests |
| Classical segmentation, marching cubes, image MCP | scikit-image | local synthetic tests |
| VTK clip and VTP | VTK 9 | local synthetic tests |
| Classic DICOM | pydicom 3; optional pixel decoders | implemented, runtime test pending in full CI |
| NIfTI/NRRD/MHA | SimpleITK 2.x | implemented, runtime test pending in full CI |
| Surface centerlines | VMTK + matching VTK | adapter implemented, runtime validation pending |
| EONMesh | pinned downstream revision | recipe checked, actual mesh run pending |

Install SimpleITK and pydicom with `pip install '.[medical]'`. Transfer-syntax support depends on installed pixel data decoders. Install appropriate pydicom decoder packages separately for compressed series and validate their decoding against known references. GDCM is supplied through ITK/SimpleITK for the formats it supports; the DICOM series reader explicitly uses pydicom. Only a metadata-minimal derived-volume export is provided, not a DICOM PS3.15 de-identification tool.

VMTK is often installed in a compatible conda-forge environment. For example, inspect available platform builds with `conda search -c conda-forge vmtk`, then create a matching environment and install EONMedImage without replacing its VTK build. Record Python, VTK, VMTK and NumPy versions. Test `from vmtk import vmtkscripts` and run a surface centerline case before claiming backend support. `vmtk_paths` requires explicit input surface vertex IDs and requests `idlist`; check that the prepared surface's IDs survive the backend's preprocessing. The input must be clean, suitable for VMTK and reviewed. The native image-path backend is available independently. This baseline does not promise that VMTK builds exist for every Python/OS combination.

The CI matrix is supplied as source; no GitHub Actions run has yet been triggered in the empty repository. Dependencies are bounded rather than fully locked to tested wheel hashes. Record `python -m pip freeze` per accepted run and preserve test logs. Reuse prior validation when code, dependency identity and relevant input hashes are unchanged.
