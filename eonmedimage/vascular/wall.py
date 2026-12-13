"""Thickness provenance and geometric estimates on aligned image labels."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt

@dataclass(frozen=True)
class Thickness:
    value_mm: np.ndarray
    source: str
    method: str

    def __post_init__(self):
        a=np.array(self.value_mm,float,copy=True)
        if not a.size or not np.isfinite(a).all() or (a<=0).any() or self.source not in ('user_assumption','image_derived_estimate'):
            raise ValueError('positive thickness with explicit provenance required')
        a.setflags(write=False); object.__setattr__(self,'value_mm',a)

    def sensitivity(self,factors):
        f=np.asarray(factors,float)
        if f.ndim!=1 or not len(f) or not np.isfinite(f).all() or (f<=0).any(): raise ValueError('positive factors required')
        return [Thickness(self.value_mm*x,'user_assumption',f'sensitivity of {self.source}: {x:g}') for x in f]


def assumed(value_mm):
    return Thickness(value_mm,'user_assumption','explicit parameter')


def distance_estimate(inner,outer):
    """Nearest exterior voxel-centre distance at lumen boundary; resolution-limited, not true normal thickness."""
    from scipy.ndimage import binary_erosion
    if inner.kind!='mask' or outer.kind!='mask' or inner.shape!=outer.shape or not inner.spatial.same(outer.spatial): raise ValueError('aligned binary masks required')
    a,b=inner.data.astype(bool),outer.data.astype(bool)
    if not a.any() or np.any(a&~b) or np.array_equal(a,b): raise ValueError('outer envelope must strictly contain lumen')
    # Reject truncation: a voxel-center estimate cannot determine the true exterior on a cropped edge.
    if any(np.take(b,i,axis=ax).any() for ax in range(3) for i in (0,-1)): raise ValueError('outer envelope touches image border')
    rim=a&~binary_erosion(a)
    d=distance_transform_edt(b,sampling=inner.spatial.spacing)
    return inner.spatial.world(np.argwhere(rim)),Thickness(d[rim],'image_derived_estimate','nearest exterior voxel centre; resolution-limited')
