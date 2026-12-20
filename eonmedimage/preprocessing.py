"""All distances and Gaussian widths are physical millimetres."""
import math

import numpy as np
from scipy import ndimage as ndi

from .core.image import Spatial, ImageVolume, nearest_label_indices

_NATIVE_LIMIT = 128_000_000
_TILE_VOXELS = 65_536


def resample(volume, spacing, *, order=None, fill=0, max_voxels=128_000_000):
    s = np.asarray(spacing,float)
    sp = Spatial(volume.spatial.origin,s,volume.spatial.direction)
    shape = np.floor((np.array(volume.shape)-1)*volume.spatial.spacing/s + 1e-9)+1
    if not np.isfinite(shape).all() or np.prod(shape)>max_voxels:
        raise ValueError("resampling exceeds voxel budget")
    return resample_to(volume, sp, tuple(map(int, shape)), order=order, fill=fill, max_voxels=max_voxels)


def resample_to(volume, spatial, shape, *, order=None, fill=0, max_voxels=128_000_000):
    """Pull intensities or exact segmentation IDs onto another LPS grid."""
    return _resample_grid(volume, spatial, shape, order, fill, max_voxels)


def _background(volume, order, fill):
    value = np.asarray(fill)
    if value.ndim or value.dtype.kind not in "buif" or not np.isfinite(value):
        raise ValueError("finite scalar fill required")
    fill = value.item()
    dtype = volume.data.dtype
    if volume.kind == "mask" and fill not in (0, 1):
        raise ValueError("binary mask fill required")
    if volume.kind == "label":
        maximum = 1 if dtype.kind == "b" else int(np.iinfo(dtype).max)
        if int(fill) != fill or not 0 <= int(fill) <= maximum:
            raise ValueError("invalid label fill")
    if order:
        fill = float(fill)
        if not math.isfinite(fill):
            raise ValueError("fill outside float64 range")
        return fill
    if dtype.kind == "b":
        return bool(fill)
    if dtype.kind in "iu":
        # Preserve the previous saturated, half-away-from-zero integer
        # intensity fill without passing integer label IDs through double.
        n = int(fill)
        if value.dtype.kind == "f" and abs(fill-n) >= .5:
            n += 1 if fill > 0 else -1
        info = np.iinfo(dtype)
        return max(int(info.min), min(n, int(info.max)))
    with np.errstate(over="ignore"):
        result = dtype.type(fill)
    if not np.isfinite(result):
        raise ValueError("fill outside source dtype range")
    return result.item()


def _pull_map(source, target, transform):
    # Subtract physical origins before applying the inverse voxel matrix.
    # Multiplying two homogeneous transforms can lose a boundary plane.
    rotation, shift = (np.eye(3), np.zeros(3)) if transform is None else (
        transform[:3, :3], transform[:3, 3])
    if np.array_equal(rotation, np.eye(3)) and np.array_equal(source.direction, target.direction):
        matrix = np.diag(target.spacing/source.spacing)
    else:
        matrix = np.linalg.solve(source.matrix, rotation @ target.matrix)
    offset = np.linalg.solve(source.matrix, (rotation @ target.origin - source.origin) + shift)
    if not np.isfinite(matrix).all() or not np.isfinite(offset).all():
        raise ValueError("nonfinite resampling transform")
    return matrix, offset


def _reference(data, shape, matrix, offset, order, fill, tol):
    """Bound coordinate storage even for oblique transforms and 64-bit labels."""
    hi = np.array(data.shape)-1
    diag = matrix.diagonal()
    if (np.array_equal(matrix, np.diag(diag)) and np.all(diag >= 0)
            and np.all(offset >= 0) and np.all(diag*(np.array(shape)-1)+offset <= hi)):
        # Common axis-aligned spacing change with no out-of-field points.
        if order:
            return ndi.affine_transform(data, matrix, offset, output_shape=shape, output=float,
                                        order=order, mode="constant", cval=fill)
        if max(shape) <= _TILE_VOXELS:
            axes = [np.arange(n)*scale+b for n, scale, b in zip(shape, diag, offset)]
            indices = [nearest_label_indices(axis, last, tol) for axis, last in zip(axes, hi)]
            return data[np.ix_(*indices)]
    if order == 3:
        data = ndi.spline_filter(data, order=3, mode="constant")
    result = np.empty(shape, dtype=float if order else data.dtype)
    flat = result.reshape(-1)
    for start in range(0, flat.size, _TILE_VOXELS):
        out = flat[start:start+_TILE_VOXELS]
        xy, z = np.divmod(np.arange(start, start+len(out)), shape[2])
        x, y = np.divmod(xy, shape[1])
        coords = np.array([a*x+b*y+c*z+d for (a, b, c), d in zip(matrix, offset)])
        if not np.isfinite(coords).all():
            raise ValueError("nonfinite resampling coordinate")
        inside = np.all((coords >= -tol) & (coords <= hi[:, None]+tol), axis=0)
        np.clip(coords, 0, hi[:, None], out=coords)
        if order:
            ndi.map_coordinates(data, coords, output=out, order=order, mode="constant",
                                cval=fill, prefilter=False)
        else:
            indices = nearest_label_indices(coords, hi[:, None], tol)
            out[:] = data[tuple(indices)]
        out[~inside] = fill
    return result


def _resample_grid(volume, spatial, shape, order, fill, max_voxels, transform=None):
    if (len(shape) != 3 or any(isinstance(n, (bool, np.bool_)) or
            not isinstance(n, (int, np.integer)) or n < 1 for n in shape)):
        raise ValueError("positive 3D shape required")
    shape = tuple(map(int, shape))
    size = math.prod(shape)
    if (isinstance(max_voxels, (bool, np.bool_)) or not isinstance(max_voxels, (int, np.integer))
            or size > int(max_voxels)):
        raise ValueError("resampling exceeds voxel budget")
    if order is None:
        order = int(volume.kind == "intensity")
    if order not in (0, 1, 3) or (volume.kind != "intensity" and order != 0):
        raise ValueError("label/mask interpolation must be nearest neighbor")
    order = int(order)
    fill = _background(volume, order, fill)
    matrix, offset = _pull_map(volume.spatial, spatial, transform)
    # Allow inverse-affine roundoff at voxel centers and half ties only.
    scale = max(*volume.shape, *shape, np.max(np.abs(volume.spatial.origin))/volume.spatial.spacing.min(),
                np.max(np.abs(spatial.origin))/volume.spatial.spacing.min())
    tol = min(1e-8, 64*np.finfo(float).eps*scale)
    data = volume.data
    if order and data.dtype.kind == "f" and data.dtype.itemsize not in (4, 8):
        data = data.astype(float)
        if not np.isfinite(data).all():
            raise ValueError("intensity cannot be represented as finite float64")
    # Importing crop or gaussian should not initialize an optional extension.
    native = None
    if (order != 3 and size <= _NATIVE_LIMIT
            and (data.dtype.kind != "f" or data.dtype.itemsize in (4, 8))):
        from .backend import native
    if native is not None:
        if data.flags.f_contiguous and not data.flags.c_contiguous:
            # Importers expose a transposed ZYX volume. Reverse the source
            # coordinates only, keeping target axes in their original order.
            data, matrix, offset = data.T, matrix[::-1], offset[::-1]
        if data.dtype.kind == "b":
            data = data.view(np.uint8)
        data = np.require(data, dtype=data.dtype.type, requirements=["C", "A"])
        out = native.resample_affine(data, shape, matrix, offset, order, fill, tol)
        if not order:
            out = out.astype(volume.data.dtype, copy=False)
    else:
        out = _reference(data, shape, matrix, offset, order, fill, tol)
    return ImageVolume(out, spatial, volume.kind)


def gaussian(volume, sigma_mm):
    """Smooth intensities with isotropic physical sigma and reflected boundaries."""
    width = np.asarray(sigma_mm)
    if (not isinstance(volume, ImageVolume) or volume.kind != "intensity" or width.ndim
            or width.dtype.kind not in "iuf" or not np.isfinite(width) or width < 0):
        raise ValueError("Gaussian requires intensity and a finite nonnegative width")
    with np.errstate(over="ignore"):
        sigmas = float(width) / volume.spatial.spacing
    if not np.isfinite(sigmas).all() or np.any(sigmas > 16384):
        raise ValueError("Gaussian sigma exceeds 16384 voxels on an axis")
    data = volume.data
    if data.dtype.kind == "f" and data.dtype.itemsize not in (4, 8):
        with np.errstate(over="ignore"):
            data = data.astype(float)
        if not np.isfinite(data).all():
            raise ValueError("intensity cannot be represented as finite float64")
    from .backend import native
    if native is not None and data.size <= _NATIVE_LIMIT:
        reverse = data.flags.f_contiguous and not data.flags.c_contiguous
        if reverse:
            data, sigmas = data.T, sigmas[::-1]
        dtype = np.uint8 if data.dtype.kind == "b" else data.dtype.type
        source = np.require(data, dtype=dtype, requirements=["C", "A"])
        result = native.gaussian(source, sigmas)
        if reverse:
            result = result.T
    else:
        result = ndi.gaussian_filter(data, sigmas, output=float, mode="reflect", truncate=4.)
    return volume.with_data(result)


def crop(volume, start, stop):
    a,b = np.asarray(start),np.asarray(stop)
    if a.shape!=(3,) or b.shape!=(3,) or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu' or (a<0).any() or (b>volume.shape).any() or (b<=a).any():
        raise ValueError('invalid voxel crop')
    return ImageVolume(volume.data[tuple(slice(i,j) for i,j in zip(a,b))],Spatial(volume.spatial.world(a),volume.spatial.spacing,volume.spatial.direction),volume.kind)


def vesselness(volume, sigmas_mm=(1.,2.), bright=True):
    """Hessian Frangi response on an isotropic physical grid.

    For anisotropic data and a winning scale map, use vessel_enhancement.enhance.
    """
    from skimage.filters import frangi
    s=volume.spatial.spacing
    if volume.kind!='intensity' or not np.allclose(s,s[0],rtol=1e-6):
        raise ValueError('Frangi requires an isotropic intensity image; resample explicitly')
    sigmas=np.asarray(sigmas_mm,float)
    if sigmas.ndim!=1 or not len(sigmas) or not np.isfinite(sigmas).all() or (sigmas<=0).any():
        raise ValueError('positive physical scales required')
    return volume.with_data(frangi(volume.data.astype(float),sigmas=sigmas/s[0],black_ridges=not bright))
