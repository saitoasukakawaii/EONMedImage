"""All distances and Gaussian widths are physical millimetres."""
import numpy as np
from scipy import ndimage as ndi
from .core.image import Spatial, ImageVolume


def resample(volume, spacing, *, order=None, fill=0, max_voxels=128_000_000):
    s = np.asarray(spacing,float)
    sp = Spatial(volume.spatial.origin,s,volume.spatial.direction)
    shape = np.floor((np.array(volume.shape)-1)*volume.spatial.spacing/s + 1e-9)+1
    if not np.isfinite(shape).all() or np.prod(shape)>max_voxels:
        raise ValueError("resampling exceeds voxel budget")
    return resample_to(volume, sp, tuple(shape.astype(int)), order=order, fill=fill, max_voxels=max_voxels)


def resample_to(volume, spatial, shape, *, order=None, fill=0, max_voxels=128_000_000):
    if len(shape)!=3 or any(int(x)!=x or x<1 for x in shape):
        raise ValueError('positive 3D shape required')
    from math import prod
    shape=tuple(int(x) for x in shape)
    if prod(shape)>max_voxels: raise ValueError("resampling exceeds voxel budget")
    if not np.isfinite(fill): raise ValueError("finite fill required")
    if volume.kind=="mask" and fill not in (0,1): raise ValueError("binary mask fill required")
    if volume.kind=="label":
        max_label=1 if volume.data.dtype.kind=="b" else np.iinfo(volume.data.dtype).max
        if fill<0 or int(fill)!=fill or fill>max_label: raise ValueError("invalid label fill")
    order = (0 if volume.kind!='intensity' else 1) if order is None else order
    if order not in (0,1,3) or (volume.kind!='intensity' and order!=0):
        raise ValueError('label/mask interpolation must be nearest neighbor')
    a = np.linalg.solve(volume.spatial.matrix, spatial.matrix)
    b = volume.spatial.index(spatial.origin)
    source = volume.data if order==0 else volume.data.astype(float)
    data = ndi.affine_transform(source,a,b,output_shape=tuple(shape),order=order,mode='constant',cval=fill)
    return ImageVolume(data,spatial,volume.kind)


def gaussian(volume, sigma_mm):
    if volume.kind!='intensity' or not np.isfinite(sigma_mm) or sigma_mm<0:
        raise ValueError('Gaussian requires intensity and nonnegative width')
    return volume.with_data(ndi.gaussian_filter(volume.data.astype(float),sigma_mm/volume.spatial.spacing))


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
