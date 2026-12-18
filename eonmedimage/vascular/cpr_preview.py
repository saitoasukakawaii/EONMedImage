"""Read and preview locally generated CPR data without an affine-image fiction."""
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .. import slab
from .cpr import MAX_PIXELS, MAX_STATIONS, MAX_VIEWS, MAX_HALF_SAMPLES, pixel_ray

_REQUIRED = {'metadata', 'arc_length_mm', 'offset_mm', 'angles_deg', 'origins_lps_mm',
             'u_lps', 'v_lps', 'tangent_lps', 'source_vertex_index', 'intensity', 'valid'}
_SLAB = {'projection.npy', 'depth_offsets_mm.npy', 'valid_count.npy', 'center_valid.npy'}


def read_cpr(path):
    """Load a bounded local CPR archive and check its display contract."""
    p = Path(path)
    if not p.is_file() or p.is_symlink() or p.suffix.lower() != '.npz':
        raise ValueError('local CPR NPZ file required')
    with ZipFile(p) as z:
        files = z.infolist()
        names = [f.filename for f in files]
        expected = {k+'.npy' for k in _REQUIRED}
        extra = set(names) - expected - {'overlay.npy'}
        # Allow the v1 intensity, validity and optional label plus a v2
        # uint16 count, center mask and (for extrema) float64 depth.
        bytes_per_pixel = 17 + (3 if extra else 0) + (8 if 'peak_offset_mm.npy' in extra else 0)
        if (len(names) != len(set(names)) or not expected <= set(names)
                or extra not in (set(), _SLAB, _SLAB | {'peak_offset_mm.npy'})
                or sum(f.file_size for f in files) > MAX_PIXELS*bytes_per_pixel + 2_000_000):
            raise ValueError('unexpected or oversized CPR archive')
    with np.load(p, allow_pickle=False) as z:
        raw = z['metadata']
        if raw.shape != () or raw.dtype.kind != 'U' or raw.nbytes > 256_000:
            raise ValueError('invalid CPR metadata')
        meta = json.loads(raw.item())
        if (not isinstance(meta, dict) or type(meta.get('version')) is not int
                or meta['version'] != (2 if extra else 1)
                or meta.get('schema') != 'eonmedimage.curved-reformat'
                or meta.get('coordinate_system') != 'LPS' or meta.get('units') != 'mm'
                or meta.get('axis_order') != ['view','station','offset']
                or meta.get('affine_image') is not False):
            raise ValueError('unsupported CPR metadata')
        data = {k:z[k] for k in z.files if k!='metadata'}
    intensity,valid = data['intensity'],data['valid']
    if intensity.ndim != 3:
        raise ValueError('invalid CPR dimensions')
    a,s,t = intensity.shape
    if (not 1<=a<=MAX_VIEWS or not 2<=s<=MAX_STATIONS or not 3<=t<=2*MAX_HALF_SAMPLES+1
            or t%2!=1 or intensity.size>MAX_PIXELS or valid.shape!=intensity.shape
            or valid.dtype.kind!='b' or intensity.dtype.kind!='f'
            or not np.isfinite(intensity[valid]).all() or not np.isnan(intensity[~valid]).all()
            or meta.get('shape')!=list(intensity.shape) or meta.get('valid_pixels')!=int(valid.sum())):
        raise ValueError('inconsistent CPR intensity or validity')
    for name,shape in [('arc_length_mm',(s,)),('offset_mm',(t,)),('angles_deg',(a,)),
                       ('origins_lps_mm',(s,3)),('u_lps',(s,3)),('v_lps',(s,3)),('tangent_lps',(s,3))]:
        x = data[name]
        if x.shape!=shape or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
            raise ValueError('invalid CPR coordinates')
    arc,off,angles = (data[k] for k in ('arc_length_mm','offset_mm','angles_deg'))
    if (arc[0]!=0 or np.any(np.diff(arc)<=0) or off[t//2]!=0 or np.any(np.diff(off)<=0)
            or not np.allclose(off,-off[::-1],rtol=1e-12,atol=0)
            or np.any(angles<0) or np.any(angles>=180) or len(np.unique(angles))!=a):
        raise ValueError('invalid CPR axes')
    frame = np.stack([data[k] for k in ('u_lps','v_lps','tangent_lps')],axis=-1)
    if not np.allclose(np.swapaxes(frame,-1,-2)@frame,np.eye(3),rtol=0,atol=1e-7) or not np.allclose(np.linalg.det(frame),1,rtol=0,atol=1e-7):
        raise ValueError('invalid CPR frames')
    ids=data['source_vertex_index']
    if (ids.shape!=(s,) or ids.dtype.kind!='i' or np.any(ids < -1) or ids[0]!=0 or ids[-1]<1
            or not np.array_equal(ids[ids>=0],np.arange(np.count_nonzero(ids>=0)))):
        raise ValueError('invalid source vertex mapping')
    if meta.get('overlay_supplied') is not ('overlay' in data):
        raise ValueError('inconsistent CPR overlay metadata')
    if 'overlay' in data:
        overlay=data['overlay']
        if overlay.shape!=intensity.shape or overlay.dtype.kind not in 'bui' or np.any(overlay<0) or np.any(overlay[~valid]!=0):
            raise ValueError('invalid CPR overlay')
    slab.validate_projection(meta, data)
    return meta,data


def _label_support(data):
    return data['center_valid'] if data.get('projection') == 'mean' else data['valid']


def preview_rgb(data, view, low, high, *, label_id=None):
    """Window intensities; tint invalid samples and optionally one exact label ID."""
    if type(view) is not int or not 0<=view<len(data['angles_deg']):
        raise ValueError('invalid CPR view')
    if not math.isfinite(low) or not math.isfinite(high) or low>=high or not math.isfinite(high-low):
        raise ValueError('finite increasing grayscale window required')
    val=data['intensity'][view]; valid=data['valid'][view]
    gray=np.zeros(val.shape,np.uint8)
    gray[valid]=np.rint(255*((np.clip(val[valid],low,high)-low)/(high-low))).astype(np.uint8)
    rgb=np.repeat(gray[:,:,None],3,axis=2)
    rgb[~valid]=(90,28,68)
    if label_id is not None:
        mask = slab.label_mask(data, view, label_id)
        rgb[mask]=np.rint(.55*rgb[mask]+.45*np.array([0,230,255])).astype(np.uint8)
    return rgb


def pixel_info(data, view, station, offset):
    p, normal = pixel_ray(data,view,station,offset)
    at=(view,station,offset); valid=bool(data['valid'][at])
    info = {'arc_length_mm':float(data['arc_length_mm'][station]),'offset_mm':float(data['offset_mm'][offset]),
            'lps_mm':p.tolist(),'valid':valid,
            'intensity':float(data['intensity'][at]) if valid else None,
            'label':str(int(data['overlay'][at])) if 'overlay' in data and _label_support(data)[at] else None}
    info.update(slab.projection_info(data, at, p, normal))
    return info
