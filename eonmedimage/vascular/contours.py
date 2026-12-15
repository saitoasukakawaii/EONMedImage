"""Parallel-transport section frames, physical image reslices and contour extraction."""
from dataclasses import dataclass
import numpy as np
from ..backend import native
from scipy.ndimage import map_coordinates
from skimage.measure import find_contours
from .paths import VesselPath


@dataclass(frozen=True,eq=False)
class Frame:
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    tangent: np.ndarray

    def __post_init__(self):
        o,u,v,t=(np.array(x,float,copy=True) for x in (self.origin,self.u,self.v,self.tangent))
        if any(x.shape!=(3,) for x in (o,u,v,t)) or not np.isfinite([o,u,v,t]).all(): raise ValueError('invalid section frame')
        mat=np.column_stack((u,v,t))
        if not np.allclose(mat.T@mat,np.eye(3),atol=1e-7) or not np.isclose(np.linalg.det(mat),1,atol=1e-7): raise ValueError('right-handed orthonormal frame required')
        for k,x in zip(('origin','u','v','tangent'),(o,u,v,t)):
            x.setflags(write=False); object.__setattr__(self,k,x)

    def world(self,uv):
        a=np.asarray(uv,float); return self.origin+a[...,0,None]*self.u+a[...,1,None]*self.v


def frames(path: VesselPath):
    p=path.points; ds=np.diff(p,axis=0); ds/=np.linalg.norm(ds,axis=1)[:,None]
    tang=np.vstack([ds[0],ds[:-1]+ds[1:],ds[-1]])
    norm=np.linalg.norm(tang,axis=1)
    if (norm<1e-8).any(): raise ValueError('path reverses direction')
    tang/=norm[:,None]
    axis=np.eye(3)[np.argmin(np.abs(tang[0]))]; u=axis-axis@tang[0]*tang[0]; u/=np.linalg.norm(u)
    result=[]
    for i,t in enumerate(tang):
        if i:
            old=tang[i-1]; cross=np.cross(old,t); c=float(old@t)
            if c<-1+1e-8: raise ValueError('antiparallel consecutive tangent')
            # Rodrigues minimal rotation without normalizing a vanishing cross product.
            u=u+np.cross(cross,u)+np.cross(cross,np.cross(cross,u))/(1+c)
            u-=u@t*t; u/=np.linalg.norm(u)
        result.append(Frame(p[i],u,np.cross(t,u),t))
    return result


def reslice(volume,frame,half_width_mm,step_mm):
    if not np.isfinite([half_width_mm,step_mm]).all() or half_width_mm<=0 or step_mm<=0: raise ValueError('positive section dimensions required')
    n=int(np.ceil(half_width_mm/step_mm));
    if n>2048: raise ValueError('section exceeds grid budget')
    grid=np.arange(-n,n+1)*step_mm
    uv=np.stack(np.meshgrid(grid,grid,indexing='ij'),axis=-1)
    ijk=volume.spatial.index(frame.world(uv))
    if native is not None and volume.kind=="intensity":
        valid = ((ijk>=0)&(ijk<=np.asarray(volume.shape)-1)).all(axis=-1)
        data = np.zeros(ijk.shape[:2],float)
        data[valid] = native.linear(np.require(volume.data,requirements=["C","A"]),ijk[valid])
    else:
        data=map_coordinates(volume.data.astype(float),np.moveaxis(ijk,-1,0),order=1 if volume.kind=='intensity' else 0,mode='constant',cval=0)
    return grid,data


def signed_area(uv):
    p=np.asarray(uv,float); q=np.roll(p,-1,axis=0)
    return float(np.sum(p[:,0]*q[:,1]-p[:,1]*q[:,0])/2)


def _validate_polygon(uv):
    p=np.asarray(uv,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or not np.isfinite(p).all() or len(np.unique(p,axis=0))!=len(p) or abs(signed_area(p))<=1e-12: raise ValueError('simple nondegenerate closed polygon required (omit repeated endpoint)')
    q=np.roll(p,-1,axis=0)
    def cross(a,b): return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    tol=1e-12*max(1.,float(np.ptp(p,axis=0).max())**2)
    for i,(a,b) in enumerate(zip(p,q)):
        j=np.arange(i+2,len(p)-(i==0)); c,d=p[j],q[j]
        bounds=(np.maximum(np.minimum(a,b),np.minimum(c,d))<=np.minimum(np.maximum(a,b),np.maximum(c,d))+tol).all(axis=1)
        side1=cross(b-a,c-a)*cross(b-a,d-a); side2=cross(d-c,a-c)*cross(d-c,b-c)
        if np.any(bounds&(side1<=tol**2)&(side2<=tol**2)): raise ValueError('self-intersecting contour')
    return p if signed_area(p)>0 else p[::-1]


def single_boundary(region, error):
    """Return a closed foreground boundary in row-column order."""
    if native is not None:
        try:
            return native.boundary(region)
        except ValueError as exc:
            raise ValueError(error) from exc
    curves = find_contours(region.astype(float), .5)
    if len(curves)!=1 or not np.array_equal(curves[0][0],curves[0][-1]):
        raise ValueError(error)
    return curves[0]


def extract_contour(grid,data,level):
    """Require exactly one closed contour; ambiguous branches need explicit manual selection."""
    grid=np.asarray(grid,float); data=np.asarray(data,float)
    if grid.ndim!=1 or len(grid)<3 or not np.isfinite(grid).all() or (np.diff(grid)<=0).any() or data.shape!=(len(grid),len(grid)) or not np.isfinite(data).all() or not np.isfinite(level): raise ValueError('invalid section grid')
    curves=find_contours(data,level)
    if len(curves)!=1 or not np.allclose(curves[0][0],curves[0][-1],atol=1e-8,rtol=0): raise ValueError('section is empty, clipped or ambiguous')
    p=curves[0][:-1]; idx=np.arange(len(grid))
    return _validate_polygon(np.column_stack([np.interp(p[:,i],idx,grid) for i in (0,1)]))


def circle(radius,n=64):
    if not np.isfinite(radius) or radius<=0 or type(n)!=int or n<3: raise ValueError('invalid circle')
    a=2*np.pi*np.arange(n)/n; return radius*np.column_stack((np.cos(a),np.sin(a)))


def resample_contour(uv,n=64):
    p=_validate_polygon(uv)
    if type(n)!=int or n<3: raise ValueError('at least three samples required')
    p=np.vstack([p,p[0]]); s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; t=np.arange(n)*s[-1]/n
    return _validate_polygon(np.column_stack([np.interp(t,s,x) for x in p.T]))


def loft(section_frames,contours,n=64):
    """Open piecewise-linear loft; branch union and CAD splines are not implied."""
    from ..reconstruction import Surface
    if len(section_frames)!=len(contours) or len(contours)<2: raise ValueError('at least two paired sections required')
    rings=[]
    for frame,uv in zip(section_frames,contours):
        ring=frame.world(resample_contour(uv,n))
        if rings:
            prev=rings[-1]; pa=prev-prev.mean(axis=0); ra=ring-ring.mean(axis=0)
            shift=(native.shift(pa,ra) if native is not None and n<=4096 else
                   min(range(n),key=lambda k:np.linalg.norm(pa-np.roll(ra,k,axis=0))))
            ring=np.roll(ring,shift,axis=0)
        rings.append(ring)
    faces=[]
    for i in range(len(rings)-1):
        for j in range(n):
            a=i*n+j; b=i*n+(j+1)%n; c=b+n; d=a+n
            faces.extend([(a,b,c),(a,c,d)])
    s=Surface(np.vstack(rings),np.asarray(faces)); q=s.quality()
    if q['components']!=1 or q['nonmanifold_edges'] or len(s.boundary_loops())!=2: raise ValueError('invalid loft topology')
    return s
