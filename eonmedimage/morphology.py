"""Binary 3D morphology and voxel-center distances in physical millimetres."""
import math

import numpy as np
from scipy import ndimage as ndi

from .core.image import ImageVolume

OPERATIONS = ("dilate", "erode", "open", "close")
DISTANCE_MODES = ("inside", "outside", "signed")
_NATIVE_LIMIT = 128_000_000


def _check_mask(mask):
    if not isinstance(mask, ImageVolume) or mask.kind != "mask":
        raise ValueError("a binary mask volume is required")
    spacing = mask.spatial.spacing
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        extent = spacing*(np.asarray(mask.shape)+1.)
        if not (np.isfinite(1./(spacing*spacing)).all() and np.isfinite(4*extent*extent).all()):
            raise ValueError("invalid physical scale")


def _native_layout(data, spacing):
    # A SimpleITK XYZ view is usually contiguous in ZYX. Reflect the
    # spacing order as well, then return the output to the source axes.
    reverse = data.flags.f_contiguous and not data.flags.c_contiguous
    if reverse:
        data, spacing = data.T, spacing[::-1]
    return np.ascontiguousarray(data, dtype=np.uint8), spacing, reverse


def _inside(mask, spacing):
    # Give all six faces a real background neighbor, even for a full mask.
    return ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]


def _distance_array(data, spacing, mode):
    """Compute a field for an already validated binary volume."""
    from .backend import native

    if mode != "inside" and not data.any():
        raise ValueError("outside and signed distances require foreground")
    if native is not None and data.size <= _NATIVE_LIMIT:
        source, steps, reverse = _native_layout(data, spacing)
        result = native.distance_transform(source, steps, mode)
        return result.T if reverse else result
    mask = data.astype(bool, copy=False)
    if mode == "inside":
        return _inside(mask, spacing)
    result = ndi.distance_transform_edt(~mask, sampling=spacing)
    if mode == "signed":
        np.subtract(_inside(mask, spacing), result, out=result)
    return result


def distance_transform(mask, mode="inside"):
    """Return a float64 millimetre field on the mask's original XYZ grid.

    Inside is distance to background, including one exterior layer. Outside
    is distance to foreground. Signed is positive inside and negative outside.
    Empty masks have no finite outside or signed distance.
    """
    _check_mask(mask)
    if not isinstance(mode, str) or mode not in DISTANCE_MODES:
        raise ValueError("distance mode must be inside, outside or signed")
    field = _distance_array(mask.data, mask.spatial.spacing, mode)
    return mask.with_data(field, "intensity")


def _reference(mask, spacing, operation, radius):
    # A small explicit footprint provides an independent check of the C++
    # stencil. Large balls use an EDT to bound the work and temporary memory.
    r = min(float(np.finfo(float).max), radius*(1.+8*float(np.finfo(float).eps)))
    if r < 3*min(spacing):
        reach = np.floor(r/spacing).astype(int)
        axes = [np.arange(-n, n+1)*step for n, step in zip(reach, spacing)]
        x, y, z = np.ix_(*axes)
        ball = np.sqrt(x*x+y*y+z*z) <= r
        apply = {"dilate": ndi.binary_dilation, "erode": ndi.binary_erosion,
                 "open": ndi.binary_opening, "close": ndi.binary_closing}
        return apply[operation](mask, structure=ball, border_value=0)

    def step(source, dilate):
        if not source.any():
            return np.zeros_like(source)
        if dilate:
            return ndi.distance_transform_edt(~source, sampling=spacing) <= r
        return _inside(source, spacing) > r

    first = operation in ("dilate", "close")
    result = step(mask, first)
    return step(result, not first) if operation in ("open", "close") else result


def binary_morphology(mask, operation, radius_mm):
    """Apply a closed physical ball with zero exterior on each pass."""
    from .backend import native

    _check_mask(mask)
    if not isinstance(operation, str) or operation not in OPERATIONS:
        raise ValueError("morphology operation must be dilate, erode, open or close")
    radius = np.asarray(radius_mm)
    if radius.ndim or radius.dtype.kind not in "iuf" or not math.isfinite(float(radius)) or radius < 0:
        raise ValueError("nonnegative finite radius_mm required")
    spacing = mask.spatial.spacing
    if native is not None and mask.data.size <= _NATIVE_LIMIT:
        source, steps, reverse = _native_layout(mask.data, spacing)
        output = native.binary_morphology(source, steps, operation, float(radius))
        if reverse:
            output = output.T
    else:
        output = _reference(mask.data.astype(bool, copy=False), spacing, operation, float(radius))
    return mask.with_data(output, "mask")
