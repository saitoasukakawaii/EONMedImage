"""Deterministic analytic digital phantoms; no patient information."""
import numpy as np
from .core.image import Spatial, ImageVolume


def tube(shape=(41,41,61), spacing=(.5,.5,.5), radius_mm=5., taper=0.):
    """Axis-aligned straight or linearly tapered tube with synthetic contrast."""
    if len(shape)!=3 or min(shape)<3 or radius_mm<=0 or not np.isfinite([radius_mm,taper]).all(): raise ValueError('invalid tube phantom')
    sp=Spatial(-.5*(np.asarray(shape)-1)*np.asarray(spacing),spacing)
    x,y,z=np.ogrid[:shape[0],:shape[1],:shape[2]]
    x=x*spacing[0]+sp.origin[0]; y=y*spacing[1]+sp.origin[1]; z=z*spacing[2]+sp.origin[2]
    r=radius_mm+taper*z
    if r.min()<=0: raise ValueError('nonpositive phantom radius')
    mask=x*x+y*y<=r*r
    mask=np.broadcast_to(mask,shape).copy()
    return ImageVolume(np.where(mask,300.,-100.),sp),ImageVolume(mask,sp,'mask')


def bifurcation(shape=(65,41,65), spacing=(.5,.5,.5), radius_mm=2.5):
    """Y-shaped union of three analytic segment-distance tubes."""
    if radius_mm<=0 or not np.isfinite(radius_mm): raise ValueError('positive radius required')
    sp=Spatial(-.5*(np.asarray(shape)-1)*np.asarray(spacing),spacing)
    xyz=sp.world(np.moveaxis(np.indices(shape),0,-1))
    joint=np.array([0.,0.,0.]); start=np.array([0.,0.,-12.]); ends=[np.array([-8.,0.,12.]),np.array([8.,0.,12.])]
    mask=np.zeros(shape,bool)
    for a,b in [(start,joint),*( (joint,end) for end in ends)]:
        d=b-a; t=np.clip(np.einsum('...i,i->...',xyz-a,d)/(d@d),0,1)
        mask |= np.linalg.norm(xyz-a-t[...,None]*d,axis=-1)<=radius_mm
    return ImageVolume(np.where(mask,300.,-100.),sp),ImageVolume(mask,sp,'mask'),start,ends
