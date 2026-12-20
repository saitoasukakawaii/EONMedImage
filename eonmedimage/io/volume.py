"""Metadata-minimal IO. NPZ is a portable, synthetic-test format, not a DICOM substitute."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import shutil
from tempfile import TemporaryDirectory
import numpy as np
from ..core.image import Spatial, ImageVolume


def _sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise RuntimeError('install eonmedimage[medical] for NIfTI/NRRD/MHA') from exc
    return sitk


@contextmanager
def _itk_path(path, *, writing=False):
    """Avoid lossy filename conversion in Windows ITK single-file image drivers."""
    if os.name != "nt" or str(path).isascii():
        yield str(path)
        return
    try:
        relative = os.path.relpath(path)
    except ValueError:  # A different Windows drive.
        relative = None
    if relative and relative.isascii():
        yield relative
        return
    # Python opens the Unicode path. Keep the original suffix for ITK dispatch.
    suffix = ".nii.gz" if path.name.lower().endswith(".nii.gz") else path.suffix.lower()
    with TemporaryDirectory(prefix="medimg-") as tmp:
        if not tmp.isascii():
            raise ValueError("configure an ASCII-only local temporary directory for Windows ITK")
        staged = Path(tmp)/("image" + suffix)
        if not writing:
            shutil.copyfile(path, staged)
        yield str(staged)
        if writing:
            shutil.copyfile(staged, path)


def read_volume(path, kind='intensity'):
    p = Path(path)
    if p.suffix.lower() == '.npz':
        with np.load(p, allow_pickle=False) as f:
            return ImageVolume(f['data'], Spatial.from_dict(json.loads(f['spatial'].item())), kind)
    if not p.name.lower().endswith(('.nii', '.nii.gz', '.nrrd', '.mha')):
        raise ValueError('supported formats: NPZ, NIfTI, NRRD, MHA')
    sitk = _sitk()
    with _itk_path(p) as source:
        img = sitk.ReadImage(source)
    if img.GetDimension() != 3 or img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('only scalar 3D images are supported')
    a = sitk.GetArrayFromImage(img).transpose(2, 1, 0)
    return ImageVolume(a, Spatial(img.GetOrigin(), img.GetSpacing(), np.array(img.GetDirection()).reshape(3,3)), kind)


def write_volume(volume, path):
    p = Path(path)
    if p.suffix.lower() == '.npz':
        # NumPy appends ".npz" to paths ending in ".NPZ", bypassing the
        # caller's overwrite check. Always write to the requested path.
        with p.open('wb') as stream:
            np.savez_compressed(stream, data=volume.data, spatial=json.dumps(volume.spatial.to_dict()))
        return
    if not p.name.lower().endswith(('.nii', '.nii.gz', '.nrrd', '.mha')):
        raise ValueError('unsupported volume output')
    sitk = _sitk()
    data = volume.data.astype(np.uint8) if volume.data.dtype.kind == 'b' else volume.data
    img = sitk.GetImageFromArray(data.transpose(2,1,0))
    img.SetOrigin(tuple(volume.spatial.origin)); img.SetSpacing(tuple(volume.spatial.spacing))
    img.SetDirection(tuple(volume.spatial.direction.ravel()))
    # Do not propagate arbitrary header or patient metadata.
    with _itk_path(p, writing=True) as target:
        sitk.WriteImage(img, target, True)
