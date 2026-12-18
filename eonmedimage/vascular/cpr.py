"""Local research CPR: explicit non-affine LPS map and validity, no solver."""
import json
import math
from pathlib import Path

import numpy as np
from ..backend import native
from scipy.ndimage import map_coordinates

from .. import slab
from ..core.image import ImageVolume
from ..io.volume import read_volume
from .contours import frames
from .paths import VesselPath

MAX_STATIONS = 4096
MAX_HALF_SAMPLES = 512
MAX_VIEWS = 16
MAX_PIXELS = 4_000_000


def positive(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be positive and finite')
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return x


def stations(path, step):
    """Subdivide each segment, retaining every original vertex exactly."""
    if not isinstance(path, VesselPath) or len(path.points) > MAX_STATIONS:
        raise ValueError('invalid centerline or too many original vertices')
    step = positive(step, 'station_step_mm')
    length = np.diff(path.arc_length)
    ratio = length/step
    if not np.isfinite(ratio).all() or np.any(ratio > MAX_STATIONS) or np.any(length <= 0):
        raise ValueError('invalid centerline length or station budget')
    count = np.ceil(ratio).astype(int)
    if int(count.sum())+1 > MAX_STATIONS:
        raise ValueError('station budget exceeded')
    points = [path.points[0]]
    source_vertices = [0]
    arc = [0.]
    original = path.arc_length
    for i,n in enumerate(count):
        for k in range(1,n+1):
            points.append(path.points[i+1] if k == n else path.points[i]+(path.points[i+1]-path.points[i])*(k/n))
            arc.append(original[i+1] if k == n else original[i]+length[i]*(k/n))
            source_vertices.append(i+1 if k == n else -1)
    return VesselPath(points), np.asarray(arc), np.asarray(source_vertices)


def _view_axes(angle_deg, u, v):
    """Rotate the transported transverse frame into offset and depth axes."""
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    return c*u + s*v, -s*u + c*v


def curved_reformat(image, path, *, half_width_mm, sample_step_mm, station_step_mm,
                    angles_deg=(0.,90.), overlay=None, projection='single',
                    slab_thickness_mm=None, slab_step_mm=None):
    """Return arrays indexed [view, station, offset]. Invalid intensity is NaN.

    Offsets are physical mm; station distances may be nonuniform. Sample maps
    are not an affine image, nor necessarily injective near bends/branches.
    Slabs extend along the local transverse direction at angle + 90 degrees.
    """
    if not isinstance(image, ImageVolume) or image.kind != 'intensity':
        raise ValueError('scalar intensity ImageVolume required')
    if overlay is not None and (not isinstance(overlay, ImageVolume) or overlay.kind not in ('mask','label')
            or overlay.shape != image.shape or not overlay.spatial.same(image.spatial)):
        raise ValueError('overlay must be aligned mask or integer label volume')
    width = positive(half_width_mm, 'half_width_mm')
    step = positive(sample_step_mm, 'sample_step_mm')
    ratio = width/step
    if not math.isfinite(ratio) or ratio > MAX_HALF_SAMPLES:
        raise ValueError('offset budget exceeded')
    n = math.ceil(ratio)
    angles = np.asarray(angles_deg)
    if (angles.ndim != 1 or not 1 <= len(angles) <= MAX_VIEWS or angles.dtype.kind not in 'iuf'
            or not np.isfinite(angles).all() or np.any(angles < 0) or np.any(angles >= 180)
            or len(np.unique(angles)) != len(angles)):
        raise ValueError('distinct finite view angles in [0,180) required')
    angles = angles.astype(float)
    p, arc, vertices = stations(path, station_step_mm)
    shape = (len(angles), len(arc), 2*n+1)
    if math.prod(shape) > MAX_PIXELS:
        raise ValueError('CPR pixel budget exceeded')
    depths = slab.depth_grid(projection, slab_thickness_mm, slab_step_mm, math.prod(shape))
    offsets = np.arange(-n,n+1)*step
    if not np.isfinite(offsets).all():
        raise ValueError('nonfinite offset coordinates')
    fs = frames(p)
    origins = p.points
    u = np.array([f.u for f in fs]); v = np.array([f.v for f in fs])
    tangent = np.array([f.tangent for f in fs])
    result = {'arc_length_mm': arc, 'offset_mm': offsets, 'angles_deg': angles,
              'origins_lps_mm': origins, 'u_lps': u, 'v_lps': v, 'tangent_lps': tangent,
              'source_vertex_index': vertices, 'intensity': np.full(shape, np.nan),
              'valid': np.zeros(shape, bool)}
    if overlay is not None:
        result['overlay'] = np.zeros(shape, dtype=overlay.data.dtype)
    if depths is not None:
        views = ((origins, *_view_axes(angle, u, v)) for angle in angles)
        return slab.project(result, image, overlay, projection, depths, views)
    hi = np.asarray(image.shape)-1
    # Tolerate only inverse-affine roundoff at the voxel-center boundary.
    tol = 64*np.finfo(float).eps*max(1.,float(np.max(hi)))
    for i, angle in enumerate(np.deg2rad(angles)):
        direction = np.cos(angle)*u + np.sin(angle)*v
        if native is not None and overlay is None:
            result["intensity"][i],result["valid"][i] = native.scan(
                np.require(image.data,requirements=["C","A"]),origins,direction,offsets,
                image.spatial.origin,np.linalg.inv(image.spatial.matrix),tol)
            continue
        world = origins[:,None,:] + offsets[None,:,None]*direction[:,None,:]
        ijk = image.spatial.index(world)
        if not np.isfinite(ijk).all():
            raise ValueError('nonfinite CPR image coordinates')
        valid = np.all((ijk >= -tol)&(ijk <= hi+tol),axis=-1)
        coords = np.clip(ijk[valid],0,hi)
        result['valid'][i] = valid
        if len(coords):
            if native is not None:
                samples = native.linear(np.require(image.data,requirements=["C","A"]),coords)
            else:
                samples = map_coordinates(image.data,coords.T,order=1,output=np.float64,
                                          mode="nearest",prefilter=False)
            if not np.isfinite(samples).all():
                raise ValueError('nonfinite CPR intensity samples')
            result['intensity'][i,valid] = samples
            if overlay is not None:
                nearest = slab.nearest_label_indices(coords, hi, tol)
                result['overlay'][i,valid] = overlay.data[tuple(nearest.T)]
    return result


def pixel_ray(result, view, station, offset):
    """Return the center-strip LPS point and unit direction of increasing depth."""
    indices = (view,station,offset)
    if any(type(i) is not int or not 0 <= i < n for i,n in zip(indices,result['valid'].shape)):
        raise ValueError('CPR pixel index outside grid')
    d, normal = _view_axes(result['angles_deg'][view], result['u_lps'][station],
                           result['v_lps'][station])
    return result['origins_lps_mm'][station]+result['offset_mm'][offset]*d, normal


def pixel_lps(result, view, station, offset):
    """Map a CPR integer pixel index to the LPS point at zero depth."""
    return pixel_ray(result, view, station, offset)[0]


def _json(path):
    def pairs(items):
        out = dict(items)
        if len(out) != len(items):
            raise ValueError('duplicate JSON key')
        return out
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs)


def reformat_spec(spec_path, output_path):
    spec_path = Path(spec_path).resolve()
    spec = _json(spec_path)
    required = {'image','paths','path_index','half_width_mm','sample_step_mm','station_step_mm','angles_deg','reviewed'}
    optional = {'overlay','projection','slab_thickness_mm','slab_step_mm'}
    if (not isinstance(spec, dict) or not required <= set(spec) <= required|optional
            or spec['reviewed'] is not True):
        raise ValueError('explicit reviewed CPR specification required')
    out = Path(output_path)
    if out.suffix.lower() != '.npz' or out.exists() or out.is_symlink():
        raise ValueError('new NPZ output required')
    base = spec_path.parent
    paths = _json(base/spec['paths'])
    if (paths.get('coordinate_system'),paths.get('units')) != ('LPS','mm'):
        raise ValueError('reviewed LPS/mm path required')
    i = spec['path_index']
    if type(i) is not int or not 0 <= i < len(paths['paths']):
        raise ValueError('explicit valid path_index required')
    points = paths['paths'][i]['points']
    if len(points) > MAX_STATIONS:
        raise ValueError('original path exceeds station budget')
    image = read_volume(base/spec['image'])
    overlay = read_volume(base/spec['overlay'],'label') if 'overlay' in spec else None
    result = curved_reformat(image,VesselPath(points),half_width_mm=spec['half_width_mm'],
                             sample_step_mm=spec['sample_step_mm'],station_step_mm=spec['station_step_mm'],
                             angles_deg=spec['angles_deg'],overlay=overlay,
                             projection=spec.get('projection','single'),
                             slab_thickness_mm=spec.get('slab_thickness_mm'),
                             slab_step_mm=spec.get('slab_step_mm'))
    meta = {'schema':'eonmedimage.curved-reformat','version':1,'coordinate_system':'LPS','units':'mm',
            'axis_order':['view','station','offset'],'path_index':i,'source_spatial':image.spatial.to_dict(),
            'source_shape_xyz':list(image.shape),'shape':list(result['valid'].shape),
            'valid_pixels':int(result['valid'].sum()),'overlay_supplied':overlay is not None,
            'intensity_interpolation':'trilinear','overlay_interpolation':'nearest_voxel',
            'affine_image':False,'clinical_validation':False}
    meta.update(slab.projection_metadata(result))
    with out.open('xb') as f:
        np.savez_compressed(f, metadata=json.dumps(meta,allow_nan=False), **result)
    return meta
