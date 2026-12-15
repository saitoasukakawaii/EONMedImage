"""Research-only centerline-normal measurements of explicit dissection masks."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from ..backend import native
from ..core.image import ImageVolume
from ..io.volume import read_volume
from .contours import frames
from .paths import VesselPath


REQUIRED = ('true_lumen', 'false_lumen')
OPTIONAL = ('thrombus', 'flap')
MAX_STATIONS = 2048
MAX_HALF_SAMPLES = 256
MAX_SAMPLES = 20_000_000


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a positive finite number')
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a positive finite number')
    return value


def _labels(masks):
    if not set(REQUIRED) <= set(masks) <= set(REQUIRED + OPTIONAL):
        raise ValueError('explicit true/false lumen masks and optional thrombus/flap required')
    ref = masks['true_lumen']
    if not isinstance(ref, ImageVolume):
        raise ValueError('ImageVolume masks required')
    labels = np.zeros(ref.shape, dtype=np.uint8)
    for i, name in enumerate(REQUIRED + OPTIONAL, 1):
        if name not in masks:
            continue
        v = masks[name]
        if not isinstance(v, ImageVolume) or v.kind != 'mask' or v.shape != ref.shape or not v.spatial.same(ref.spatial):
            raise ValueError('aligned binary anatomical masks required')
        m = v.data.astype(bool, copy=False)
        if np.any(labels[m]):
            raise ValueError('anatomical masks overlap')
        labels[m] = i
    if not np.any(labels == 1):
        raise ValueError('nonempty true lumen mask required')
    return ref.spatial, labels


def section_profile(masks, path, *, half_width_mm, sample_step_mm):
    """Measure every explicit path vertex; no automatic branch or tear assignment.

    A plane that exceeds the source voxel support or touches the sampled ROI
    border is invalid, with null measurements rather than truncated areas.
    """
    return _profile(masks, path, half_width_mm, sample_step_mm)


def _profile(masks, path, half_width_mm, sample_step_mm, planes=None):
    width = _positive(half_width_mm, 'half_width_mm')
    step = _positive(sample_step_mm, 'sample_step_mm')
    ratio = width/step
    if not math.isfinite(ratio) or ratio > MAX_HALF_SAMPLES or not math.isfinite(step*step) or step*step == 0:
        raise ValueError('section exceeds sampling budget or numeric range')
    n = math.ceil(ratio)
    if not isinstance(path, VesselPath) or len(path.points) > MAX_STATIONS or len(path.points)*(2*n+1)**2 > MAX_SAMPLES:
        raise ValueError('invalid path or profile exceeds sampling budget')
    s = path.arc_length
    if not np.isfinite(s).all() or np.any(np.diff(s) <= 0):
        raise ValueError('invalid path arc length')
    spatial, labels = _labels(masks)
    grid = np.arange(-n, n+1)*step
    uv = np.stack(np.meshgrid(grid, grid, indexing='ij'), axis=-1)
    extent = (n+.5)*step
    if not math.isfinite(extent):
        raise ValueError('invalid section extent')
    corners = np.array([[-extent,-extent],[-extent,extent],[extent,-extent],[extent,extent]])
    stations = []
    for i, frame in enumerate(frames(path)):
        row = {'index': i, 'arc_length_mm': float(s[i]), 'origin_lps_mm': frame.origin.tolist(),
               'normal_lps': frame.tangent.tolist(), 'u_lps': frame.u.tolist(), 'v_lps': frame.v.tolist(),
               'status': 'ok', 'flags': [], 'measurements': None}
        stations.append(row)
        corner_idx = spatial.index(frame.world(corners))
        if not np.isfinite(corner_idx).all() or np.any(corner_idx < -.5) or np.any(corner_idx >= np.asarray(labels.shape)-.5):
            row['status'] = 'outside_image_support'
            continue
        coords = spatial.index(frame.world(uv))
        if native is not None:
            plane = native.label_plane(labels,coords)
        else:
            ijk = np.floor(coords+.5).astype(np.intp)
            plane = (None if np.any(ijk < 0) or np.any(ijk >= np.asarray(labels.shape))
                     else labels[tuple(np.moveaxis(ijk, -1, 0))])
        if plane is None:
            row['status'] = 'outside_image_support'
            continue
        if planes is not None:
            # Display rows follow v and columns follow u. Preserve the exact
            # quadrature samples, including rejected edge-contact sections.
            planes[i] = plane.T.copy()
            planes[i].setflags(write=False)
        if np.any(plane[[0,-1],:]) or np.any(plane[:,[0,-1]]):
            row['status'] = 'roi_edge_contact'
            continue
        metrics = {}
        for k, name in enumerate(REQUIRED + OPTIONAL, 1):
            if name not in masks:
                metrics[name] = None
                continue
            region = plane == k
            count = int(np.count_nonzero(region))
            area = count*step**2
            if not math.isfinite(area):
                raise ValueError('nonfinite measured area')
            components = int(label(region)[1])
            if components > 1:
                row['flags'].append(f'{name}_multiple_components')
            metrics[name] = {'area_mm2': area, 'equivalent_diameter_mm': 2*math.sqrt(area/math.pi),
                             'components_4_connected': components,
                             'centroid_lps_mm': frame.world(uv[region].mean(axis=0)).tolist() if count else None}
        tl, fl = (metrics[name]['area_mm2'] for name in REQUIRED)
        total = tl+fl
        if not math.isfinite(total):
            raise ValueError('nonfinite combined labelled lumen area')
        if not tl:
            row['flags'].append('true_lumen_not_sampled')
        if not fl:
            row['flags'].append('false_lumen_not_sampled')
        if not plane[n,n]:
            row['flags'].append('center_outside_supplied_labels')
        row['measurements'] = {'labels': metrics, 'labelled_lumen_area_mm2': total,
                               'true_lumen_fraction_of_labelled_lumina': tl/total if total else None}
    return {'schema': 'eonmedimage.dissection-section-profile', 'version': 1,
            'coordinate_system': 'LPS', 'units': 'mm', 'source_spatial': spatial.to_dict(),
            'source_shape_xyz': list(labels.shape), 'supplied_labels': [k for k in REQUIRED+OPTIONAL if k in masks],
            'method': 'nearest_voxel_center_plane_quadrature', 'sample_step_mm': step,
            'requested_half_width_mm': width, 'sampled_half_extent_mm': extent,
            'clinical_validation': False, 'stations': stations}


def _json(path):
    def unique(items):
        out = dict(items)
        if len(out) != len(items):
            raise ValueError('duplicate JSON key')
        return out
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique)


def load_spec(spec_path, *, max_voxels=None):
    """Read one explicitly reviewed path and its named masks."""
    spec_path = Path(spec_path).resolve()
    spec = _json(spec_path)
    expected = {'masks','paths','path_index','half_width_mm','sample_step_mm','reviewed'}
    if set(spec) != expected or spec['reviewed'] is not True:
        raise ValueError('explicit reviewed section profile specification required')
    base = spec_path.parent
    paths = _json(base/spec['paths'])
    if (paths.get('coordinate_system'), paths.get('units')) != ('LPS','mm'):
        raise ValueError('LPS millimetre path required')
    idx = spec['path_index']
    if type(idx) is not int or not 0 <= idx < len(paths['paths']):
        raise ValueError('explicit valid path_index required')
    points = paths['paths'][idx]['points']
    if len(points) > MAX_STATIONS:
        raise ValueError('path exceeds station budget')
    if not isinstance(spec['masks'], dict) or not set(REQUIRED) <= set(spec['masks']) <= set(REQUIRED + OPTIONAL):
        raise ValueError('invalid anatomical mask inventory')
    masks = {}
    for name, filename in spec['masks'].items():
        mask = read_volume(base/filename, 'mask')
        if max_voxels is not None and mask.data.size > max_voxels:
            raise ValueError('mask exceeds interactive voxel budget')
        masks[name] = mask
    return masks, VesselPath(points), idx, spec['half_width_mm'], spec['sample_step_mm']


def measure_spec(spec_path, output_path):
    """Read a local review specification and write a new JSON report only."""
    masks, path, idx, width, step = load_spec(spec_path)
    report = section_profile(masks, path, half_width_mm=width, sample_step_mm=step)
    report['path_index'] = idx
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    with Path(output_path).open('x', encoding='utf-8') as f:
        f.write(text)
    return report
