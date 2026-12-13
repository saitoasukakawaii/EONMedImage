"""Reference waveform comparison with explicit physical units and periodic phase."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import map_coordinates
from ..core.image import Spatial
from ..vascular.contours import Frame
from .flow import FlowSeries,cycle_volume


def spatial_from_affine(matrix):
    a=np.asarray(matrix,float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1],atol=1e-9,rtol=0):
        raise ValueError('physical affine required')
    spacing=np.linalg.norm(a[:3,:3],axis=0)
    if min(spacing)<=0: raise ValueError('degenerate affine')
    return Spatial(a[:3,3],spacing,a[:3,:3]/spacing)


def slicer_plane_frame(centre,normal):
    """Slicer's point-normal plane axes: minimal RAS rotation of +Z."""
    n=np.asarray(normal,float); centre=np.asarray(centre,float)
    if n.shape!=(3,) or not np.isfinite(n).all() or np.linalg.norm(n)==0: raise ValueError('valid plane normal required')
    n=n/np.linalg.norm(n); lps_ras=np.diag([-1.,-1.,1.])
    target=lps_ras@n; z=np.array([0.,0.,1.])
    cross=np.cross(z,target); norm=np.linalg.norm(cross)
    if norm<1e-4:
        axis=np.array([0.,-1.,0.])
    else: axis=cross/norm
    angle=np.arctan2(norm,np.dot(z,target))
    r=lps_ras@Rotation.from_rotvec(axis*angle).as_matrix()
    # Near-parallel shortcut can have a tiny normal error; use the actual
    # rotated tangent for the sampling frame and reject a material mismatch.
    if np.linalg.norm(r[:,2]-n)>1e-4: raise ValueError('plane rotation mismatch')
    return Frame(centre,r[:,0],r[:,1],r[:,2])


def sampled_reference_plane(series,mask,mask_spatial,centre,normal,radius_mm,step_mm):
    """Independent physical plane quadrature on reviewed high-resolution labelmap.

    Match the SlicerHeart probe's nearest label voxel-centre disc rule.
    Velocity sampling uses EONMedImage trilinear interpolation, not upstream
    flow quantification. All arrays are xyz, components LPS m/s.
    """
    m=np.asarray(mask)
    if m.ndim!=3 or m.dtype.kind!='b' or not np.isfinite([radius_mm,step_mm]).all() or step_mm<=0 or radius_mm<step_mm:
        raise ValueError('valid reference labelmap and plane sampling required')
    f=slicer_plane_frame(centre,normal)
    n=int(np.floor(radius_mm/step_mm))
    if n>1000: raise ValueError('plane sample budget exceeded')
    grid=np.arange(-n,n+1)*step_mm
    xyz=f.world(np.stack(np.meshgrid(grid,grid,indexing='ij'),axis=-1))
    ij=np.rint(mask_spatial.index(xyz)).astype(np.int64)
    valid=np.all((ij>=0)&(ij<np.asarray(m.shape)),axis=-1)
    selected=np.zeros(valid.shape,bool)
    selected[valid]=m[tuple(ij[valid].T)]
    delta=mask_spatial.world(ij)-f.origin
    radial=delta-(delta@f.tangent)[...,None]*f.tangent
    selected&=np.linalg.norm(radial,axis=-1)<=radius_mm
    # scipy's constant-outside convention in the upstream reference probe:
    # exclude points outside measured velocity extent rather than extrapolate.
    idx=series.spatial.index(xyz)
    selected &= ((idx>=0)&(idx<=np.asarray(series.velocity.shape[1:4])-1)).all(axis=-1)
    if not selected.any(): raise ValueError('no samples in reviewed plane')
    _,q=series.sample_plane(f,grid,grid,selected)
    return q


def compare_periodic(times_s,computed_m3_s,reference_m3_s,period_s):
    t,q,r=map(lambda x:np.asarray(x,float),(times_s,computed_m3_s,reference_m3_s))
    if q.shape!=t.shape or r.shape!=t.shape: raise ValueError('waveform samples must share reviewed times')
    a=cycle_volume(t,q,period_s); b=cycle_volume(t,r,period_s)
    scale=max(float(np.max(abs(r))),1e-12)
    return {'peak_normalized_max_error':float(np.max(abs(q-r))/scale),
            'peak_normalized_rmse':float(np.sqrt(np.mean((q-r)**2))/scale),
            'computed_net_m3':a,'reference_net_m3':b,'net_error_m3':a-b}
