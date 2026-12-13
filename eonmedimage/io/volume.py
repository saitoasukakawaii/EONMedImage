"""Metadata-minimal IO. NPZ is a portable, synthetic-test format, not a DICOM substitute."""
from pathlib import Path
import json
import numpy as np
from ..core.image import Spatial, ImageVolume


def _sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise RuntimeError('install eonmedimage[medical] for NIfTI/NRRD/MHA') from exc
    return sitk


def read_volume(path, kind='intensity'):
    p = Path(path)
    if p.suffix.lower() == '.npz':
        with np.load(p, allow_pickle=False) as f:
            return ImageVolume(f['data'], Spatial.from_dict(json.loads(f['spatial'].item())), kind)
    if not p.name.lower().endswith(('.nii', '.nii.gz', '.nrrd', '.mha')):
        raise ValueError('supported formats: NPZ, NIfTI, NRRD, MHA')
    img = _sitk().ReadImage(str(p))
    if img.GetDimension() != 3 or img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('only scalar 3D images are supported')
    a = _sitk().GetArrayFromImage(img).transpose(2, 1, 0)
    return ImageVolume(a, Spatial(img.GetOrigin(), img.GetSpacing(), np.array(img.GetDirection()).reshape(3,3)), kind)


def write_volume(volume, path):
    p = Path(path)
    if p.suffix.lower() == '.npz':
        np.savez_compressed(p, data=volume.data, spatial=json.dumps(volume.spatial.to_dict()))
        return
    if not p.name.lower().endswith(('.nii', '.nii.gz', '.nrrd', '.mha')):
        raise ValueError('unsupported volume output')
    sitk = _sitk()
    data = volume.data.astype(np.uint8) if volume.data.dtype.kind == 'b' else volume.data
    img = sitk.GetImageFromArray(data.transpose(2,1,0))
    img.SetOrigin(tuple(volume.spatial.origin)); img.SetSpacing(tuple(volume.spatial.spacing))
    img.SetDirection(tuple(volume.spatial.direction.ravel()))
    # Do not propagate arbitrary header or patient metadata.
    sitk.WriteImage(img, str(p), True)
