"""Classical segmentation and independent overlapping segment representations."""
from dataclasses import dataclass, field
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import morphological_geodesic_active_contour, inverse_gaussian_gradient
from .core.image import ImageVolume, nearest_label_indices

_NATIVE_LIMIT = 128_000_000


def _interval(dtype, low, high):
    """Intersect inclusive bounds with the source type without rounding 64-bit IDs."""
    def scalar(x):
        value = np.asarray(x)
        if value.ndim or value.dtype.kind not in 'iuf' or not np.isfinite(value):
            raise ValueError('invalid threshold interval')
        return value.item()

    low, high = scalar(low), scalar(high)
    if low > high:
        raise ValueError('invalid threshold interval')
    if dtype.kind == 'f':
        limit = np.finfo(dtype).max.item()
        if high < -limit or low > limit:
            return None
        return dtype.type(max(low, -limit)).item(), dtype.type(min(high, limit)).item()
    bottom, top = (0, 1) if dtype.kind == 'b' else (int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))
    low, high = max(bottom, math.ceil(low)), min(top, math.floor(high))
    return (low, high) if low <= high else None


def _allowed(data, bounds):
    if bounds is None:
        return np.zeros(data.shape, bool)
    low, high = bounds
    return (data >= low) & (data <= high)


def threshold(volume, low, high):
    return volume.with_data(_allowed(volume.data, _interval(volume.data.dtype, low, high)), 'mask')


def seed_index(volume, point):
    """Map an LPS seed to its voxel. Half ties select the higher XYZ index."""
    p = np.asarray(point)
    if (p.shape != (3,) or p.dtype.kind not in 'iuf' or not np.isfinite(p).all()
            or any(isinstance(x, (bool, np.bool_)) for x in point)):
        raise ValueError("finite LPS seed required")
    continuous = volume.spatial.index(p)
    hi = np.asarray(volume.shape)-1
    tol = min(1e-8, 64*np.finfo(float).eps*max(
        max(volume.shape), np.max(np.abs(volume.spatial.origin))/volume.spatial.spacing.min()))
    if (not np.isfinite(continuous).all() or np.any(continuous < -.5-tol)
            or np.any(continuous >= hi+.5-tol)):
        raise ValueError('seed outside grid')
    return tuple(map(int, nearest_label_indices(np.clip(continuous, 0, hi), hi, tol)))


def region_grow(volume, seeds_lps, low, high):
    """Union of six-connected components containing the supplied LPS seeds."""
    from .backend import native

    data = volume.data
    bounds = _interval(data.dtype, low, high)
    try:
        # A repeated seed changes no component. Stream arbitrary iterables
        # and pass at most one index per source voxel to the native binding.
        indices = list(dict.fromkeys(seed_index(volume, p) for p in seeds_lps))
    except TypeError as exc:
        raise ValueError('finite LPS seed triples required') from exc
    if not indices:
        raise ValueError('at least one seed required')
    if bounds is None:
        raise ValueError('seed outside threshold mask')
    if native is not None and data.size <= _NATIVE_LIMIT and data.dtype.itemsize <= 8:
        # SimpleITK imports are typically stored as contiguous ZYX. Reverse
        # the integer indices with the view, then return to XYZ orientation.
        reverse = data.flags.f_contiguous and not data.flags.c_contiguous
        if reverse:
            data = data.T
            indices = [p[::-1] for p in indices]
        dtype = {np.bool_: np.uint8, np.float16: np.float32}.get(data.dtype.type, data.dtype.type)
        data = np.require(data, dtype=dtype, requirements=["C", "A"])
        mask = native.region_grow(data, indices, *bounds)
        return volume.with_data(mask.T if reverse else mask, 'mask')

    allowed = _allowed(data, bounds)
    at = tuple(np.asarray(indices).T)
    if not allowed[at].all():
        raise ValueError('seed outside threshold mask')
    seeds = np.zeros(volume.shape, bool)
    seeds[at] = True
    return volume.with_data(ndi.binary_propagation(
        seeds, mask=allowed, structure=ndi.generate_binary_structure(3, 1)), 'mask')


def level_set(volume, initial, iterations=25, smoothing=1, balloon=0, sigma_mm=1., alpha=100.):
    if initial.kind!='mask' or volume.shape!=initial.shape or not volume.spatial.same(initial.spatial) or not initial.data.any():
        raise ValueError('nonempty aligned initial binary mask required')
    s=volume.spatial.spacing
    if not np.allclose(s,s[0],rtol=1e-6): raise ValueError('morphological level set requires isotropic spacing')
    if type(iterations) is not int or iterations<1 or smoothing<0 or sigma_mm<=0: raise ValueError('invalid level set parameters')
    g=inverse_gaussian_gradient(volume.data.astype(float),alpha=alpha,sigma=sigma_mm/s[0])
    out=morphological_geodesic_active_contour(g,iterations,init_level_set=initial.data.astype(np.int8),smoothing=smoothing,balloon=balloon)
    return volume.with_data(out.astype(bool),'mask')


@dataclass
class Segmentation:
    reference: ImageVolume
    segments: dict = field(default_factory=dict,init=False)

    def add(self, name, mask):
        if not isinstance(name,str) or not name or name in self.segments: raise ValueError('unique segment name required')
        if mask.kind!='mask' or mask.shape!=self.reference.shape or not mask.spatial.same(self.reference.spatial):
            raise ValueError('segment grid mismatch')
        self.segments[name]=mask

    def labels(self):
        out=np.zeros(self.reference.shape,np.uint32)
        for i, mask in enumerate(self.segments.values(),1):
            if np.any((out>0)&mask.data.astype(bool)): raise ValueError('overlapping segments cannot be flattened without policy')
            out[mask.data.astype(bool)]=i
        return self.reference.with_data(out,'label'), {i:n for i,n in enumerate(self.segments,1)}

    def surface(self,name):
        from .reconstruction import mask_to_surface
        return mask_to_surface(self.segments[name])
