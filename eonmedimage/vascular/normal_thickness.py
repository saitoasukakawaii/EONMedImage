"""Image-constrained normal-ray thickness; limited by voxel resolution."""
import numpy as np
from scipy.ndimage import distance_transform_edt,map_coordinates
from ..reconstruction import mask_to_surface


def normal_thickness(inner,outer,*,max_ray_mm=15.,min_valid_fraction=.9,max_vertices=200000):
    """First outer-envelope crossing along outward lumen normals.

    Signed distance samples are interpolated in physical space. Rays that
    re-enter the lumen, start outside the envelope, or miss the envelope are
    invalid. No assumed thickness is substituted. Caps must be reviewed;
    cropped envelopes are rejected. Outer label is a reviewed envelope.
    """
    if inner.kind!='mask' or outer.kind!='mask' or inner.shape!=outer.shape or not inner.spatial.same(outer.spatial):
        raise ValueError('aligned binary lumen and outer envelope required')
    a,b=inner.data.astype(bool),outer.data.astype(bool)
    if not a.any() or np.any(a&~b) or np.array_equal(a,b) or any(np.take(b,i,axis=ax).any() for ax in range(3) for i in (0,-1)):
        raise ValueError('strict nested uncropped envelope required')
    if not np.isfinite([max_ray_mm,min_valid_fraction]).all() or max_ray_mm<=0 or not 0<min_valid_fraction<=1:
        raise ValueError('invalid ray controls')
    surf=mask_to_surface(inner)
    if len(surf.points)>max_vertices: raise ValueError('surface vertex budget exceeded')
    p,f=surf.points,surf.faces
    u,v,w=p[f].transpose(1,0,2)
    normal=np.zeros_like(p)
    for column in f.T: np.add.at(normal,column,np.cross(v-u,w-u))
    norm=np.linalg.norm(normal,axis=1)
    if np.any(norm<=0): raise ValueError('undefined surface normal')
    normal/=norm[:,None]
    spacing=inner.spatial.spacing
    def sdf(m): return distance_transform_edt(m,sampling=spacing)-distance_transform_edt(~m,sampling=spacing)
    d_outer=sdf(b); d_inner=sdf(a); step=float(min(spacing)/4)
    count=int(np.ceil(max_ray_mm/step))
    if count>2000: raise ValueError('ray sample budget exceeded')
    def sample(field,points):
        idx=inner.spatial.index(points)
        return map_coordinates(field,idx.T,order=1,mode='constant',cval=-max_ray_mm)
    thickness=np.full(len(p),np.nan)
    valid=sample(d_outer,p)>0
    active=valid.copy(); last=sample(d_outer,p); lower=np.zeros(len(p)); upper=np.zeros(len(p))
    for i in range(1,count+1):
        distance=min(i*step,max_ray_mm)
        ids=np.flatnonzero(active)
        if not len(ids): break
        x=p[ids]+distance*normal[ids]
        cur=sample(d_outer,x); lumen=sample(d_inner,x)
        reentry=lumen>max(1e-8,.1*step)
        crossed=(cur<=0)&~reentry
        hit=ids[crossed]; lower[hit]=(i-1)*step; upper[hit]=distance
        active[ids[reentry|crossed]]=False
        # Store brackets only for an accepted first crossing.
        thickness[hit]=distance
        last[ids]=cur
    ids=np.flatnonzero(np.isfinite(thickness))
    for _ in range(18):
        mid=(lower[ids]+upper[ids])/2
        z=sample(d_outer,p[ids]+mid[:,None]*normal[ids])
        lower[ids[z>0]]=mid[z>0]; upper[ids[z<=0]]=mid[z<=0]
    thickness[ids]=(lower[ids]+upper[ids])/2
    valid=np.isfinite(thickness)&(thickness>0)
    fraction=float(valid.mean())
    if fraction<min_valid_fraction: raise ValueError('insufficient valid normal rays; review envelope and caps')
    return {'points_mm':p,'normals_lps':normal,'thickness_mm':thickness,'valid':valid,
            'report':{'source':'image_derived_estimate','method':'first_outer_zero_crossing_on_lumen_normal',
            'valid_fraction':fraction,'median_mm':float(np.median(thickness[valid])),
            'p05_mm':float(np.percentile(thickness[valid],5)),'p95_mm':float(np.percentile(thickness[valid],95)),
            'voxel_diagonal_mm':float(np.linalg.norm(spacing)),'clinical_resolution_qualified':False}}
