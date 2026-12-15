"""Strict classic single-frame CT/MR series reader; no PHI is retained in the output object."""
from pathlib import Path
import numpy as np
from ..core.image import ImageVolume, Spatial


def _pydicom():
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError('install eonmedimage[medical] for DICOM') from exc
    return pydicom


def _groups(directory):
    pd = _pydicom()
    groups = {}
    for p in sorted(Path(directory).rglob('*')):
        if not p.is_file() or p.is_symlink():
            continue
        try:
            ds = pd.dcmread(p, stop_before_pixels=True)
        except pd.errors.InvalidDicomError:
            continue
        if hasattr(ds, 'SeriesInstanceUID') and hasattr(ds, 'Rows'):
            groups.setdefault(str(ds.SeriesInstanceUID), []).append(p)
    return groups


def list_series(directory):
    """Local-only selection handles; series UIDs must not be published."""
    return {k: len(v) for k, v in _groups(directory).items()}


def read_series(directory, series_uid=None):
    pd = _pydicom()
    groups = _groups(directory)
    if series_uid is None:
        if len(groups) != 1:
            raise ValueError('explicit series selection required for zero or multiple series')
        series_uid = next(iter(groups))
    if series_uid not in groups:
        raise ValueError('selected series not found')
    datasets = [pd.dcmread(p) for p in groups[series_uid]]
    return _series_volume(datasets)


def _series_volume(datasets):
    if len(datasets) < 2:
        raise ValueError('at least two slices required to establish physical spacing')
    first = datasets[0]
    orientation = np.asarray(first.ImageOrientationPatient, float)
    x, y = orientation[:3], orientation[3:]
    n = np.cross(x,y)
    d = np.column_stack((x,y,n))
    row, col = map(float, first.PixelSpacing)
    records = []
    ids = set()
    for ds in datasets:
        if (str(ds.Modality) not in ('CT','MR') or ds.Modality != first.Modality
            or int(getattr(ds,'NumberOfFrames',1)) != 1 or int(ds.SamplesPerPixel) != 1
            or ds.PhotometricInterpretation not in ('MONOCHROME1','MONOCHROME2')
            or (ds.Rows,ds.Columns) != (first.Rows,first.Columns)
            or str(getattr(ds,'FrameOfReferenceUID','')) != str(getattr(first,'FrameOfReferenceUID',''))
            or not np.allclose(ds.ImageOrientationPatient,orientation,atol=1e-6,rtol=0)
            or not np.allclose(ds.PixelSpacing,[row,col],atol=1e-6,rtol=0)):
            raise ValueError('inconsistent or unsupported classic CT/MR series')
        if str(ds.SOPInstanceUID) in ids:
            raise ValueError('duplicate DICOM instance')
        ids.add(str(ds.SOPInstanceUID))
        if str(getattr(ds,'BurnedInAnnotation','')).upper() == 'YES':
            raise ValueError('burned-in annotation present; controlled manual review required')
        if hasattr(ds,'ModalityLUTSequence') or hasattr(ds,'RealWorldValueMappingSequence'):
            raise ValueError('nonlinear modality mapping unsupported')
        p = np.asarray(ds.ImagePositionPatient,float)
        a = ds.pixel_array.astype(np.float64)
        a = a * float(getattr(ds,'RescaleSlope',1)) + float(getattr(ds,'RescaleIntercept',0))
        records.append((float(p@n),p,a.T))
    records.sort(key=lambda r:r[0])
    distances = np.array([r[0] for r in records]); delta = np.diff(distances)
    step = float(np.median(delta)); o = records[0][1]
    if step <= 0 or not np.allclose(delta, step, rtol=1e-4, atol=1e-4):
        raise ValueError('duplicate or irregular slice spacing')
    for z,p,_ in records:
        if not np.allclose(p,o+(z-distances[0])*n,rtol=0,atol=1e-3):
            raise ValueError('gantry tilt or inconsistent slice origins unsupported')
    return ImageVolume(np.stack([r[2] for r in records],axis=2),Spatial(o,[col,row,step],d))
