"""Classical segmentation and independent overlapping segment representations."""
from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import morphological_geodesic_active_contour, inverse_gaussian_gradient
from .core.image import ImageVolume


def threshold(volume, low, high):
    if not np.isfinite([low,high]).all() or low>high:
        raise ValueError('invalid threshold interval')
    return volume.with_data((volume.data>=low)&(volume.data<=high),'mask')


def seed_index(volume, point):
    p=np.asarray(point,float)
    if p.shape!=(3,) or not np.isfinite(p).all(): raise ValueError("finite LPS seed required")
    continuous=volume.spatial.index(p)
    if (continuous<-.5).any() or (continuous>=np.asarray(volume.shape)-.5).any(): raise ValueError("seed outside grid")
    idx=np.rint(continuous).astype(int)
    if (idx<0).any() or (idx>=volume.shape).any():
        raise ValueError('seed outside grid')
    return tuple(idx)


def region_grow(volume, seeds_lps, low, high):
    allowed=threshold(volume,low,high).data
    seeds=np.zeros(volume.shape,bool)
    for point in seeds_lps:
        idx=seed_index(volume,point)
        if not allowed[idx]:
            raise ValueError('seed outside threshold mask')
        seeds[idx]=True
    if not seeds.any(): raise ValueError('at least one seed required')
    return volume.with_data(ndi.binary_propagation(seeds,mask=allowed,structure=ndi.generate_binary_structure(3,1)),'mask')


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
