"""Bounded floating-point contact screening for paired, open lumen tracks."""
import numpy as np
from ..backend import native
from skimage.measure import points_in_poly

from .section_track import COUNT

EPS_MM = 1e-7
MAX_PAIRS = 300_000


def _sat(a, b):
    """Separating axes for triangles, including coplanar and segment cases."""
    if native is not None:
        return native.sat(a,b,EPS_MM)
    u = np.roll(a,-1,axis=1)-a
    v = np.roll(b,-1,axis=1)-b
    n = np.cross(u[:,0],u[:,1])[:,None,:]
    m = np.cross(v[:,0],v[:,1])[:,None,:]
    cross = np.cross(u[:,:,None,:],v[:,None,:,:]).reshape(len(a),9,3)
    axes = np.concatenate((n,m,cross,np.cross(n,u),np.cross(m,v),
                           np.cross(n,v),np.cross(m,u)),axis=1)
    # Work relative to the first corner to reduce translation-dependent errors.
    origin = a[:,:1]
    x = (a-origin) @ axes.transpose(0,2,1)
    y = (b-origin) @ axes.transpose(0,2,1)
    gap = np.maximum(x.min(1)-y.max(1),y.min(1)-x.max(1))
    return (gap <= EPS_MM*np.linalg.norm(axes,axis=2)).all(axis=1)


def _self_hits(mesh, i, j):
    ia, ib = mesh.faces[i], mesh.faces[j]
    a,b = mesh.points[ia],mesh.points[ib]
    same = ia[:,:,None]==ib[:,None,:]
    shared = same.sum(axis=(1,2))
    hits = np.zeros(len(i),bool)
    independent = shared==0
    if independent.any():
        hits[independent] = _sat(a[independent],b[independent])
    # At a common vertex, any intersection extending beyond the vertex must
    # reach one of the two opposite edges. Represent each as a segment.
    one = shared==1
    if one.any():
        e = a[one][~same[one].any(2)].reshape(-1,2,3)
        f = b[one][~same[one].any(1)].reshape(-1,2,3)
        hits[one] = _sat(e[:,[0,1,1]],b[one]) | _sat(a[one],f[:,[0,1,1]])
    # Common edge is expected. Coplanar folds on the same side are not.
    two = shared==2
    if two.any():
        mask = same[two].any(2)
        x,y = a[two][mask].reshape(-1,2,3).transpose(1,0,2)
        edge = y-x
        p = np.cross(edge,a[two][~mask]-x)
        q = np.cross(edge,b[two][~same[two].any(1)]-x)
        p /= np.linalg.norm(p,axis=1)[:,None]
        hits[two] = ((np.sum(p*q,axis=1)>0) &
                     (np.linalg.norm(np.cross(p,q),axis=1)<=EPS_MM*np.linalg.norm(edge,axis=1)))
    return hits


def _candidates(a,lo,hi,same):
    low, high = a.min(1), a.max(1)
    if native is not None:
        pairs = native.pairs(low,high,lo,hi,same,MAX_PAIRS)
        yield pairs[:,0],pairs[:,1]
        return
    for start in range(0,len(a),64):
        sl = slice(start,start+64)
        overlap = np.ones((len(a[sl]),len(lo)),bool)
        for k in range(3):
            overlap &= low[sl,k,None] <= hi[:,k]
            overlap &= high[sl,k,None] >= lo[:,k]
        i,j = np.nonzero(overlap)
        i += start
        if same:
            keep = i<j
            i,j = i[keep],j[keep]
        yield i,j


def contacts(mesh, other=None):
    """Triangle IDs and counts. Never treat an exhausted budget as a pass."""
    target = mesh if other is None else other
    a,b = mesh.points[mesh.faces],target.points[target.faces]
    lo,hi = b.min(1)-EPS_MM,b.max(1)+EPS_MM
    total = candidates = 0
    examples = []
    for i,j in _candidates(a,lo,hi,other is None):
        candidates += len(i)
        if candidates > MAX_PAIRS:
            raise ValueError("Too many candidate pairs. Shorten the station range.")
        for offset in range(0,len(i),2048):
            u,v = i[offset:offset+2048],j[offset:offset+2048]
            hit = _self_hits(mesh,u,v) if other is None else _sat(a[u],b[v])
            total += int(hit.sum())
            examples.extend(np.column_stack((u[hit],v[hit]))[:16-len(examples)].tolist())
    return dict(candidate_pairs=candidates,contact_pairs=total,first_face_pairs=examples)


def quality(mesh):
    a,b,c = mesh.points[mesh.faces].transpose(1,0,2)
    edges = np.stack([b-a,c-b,a-c],axis=1)
    area2 = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    shape = 2*np.sqrt(3)*area2 / np.sum(edges**2,axis=(1,2))
    return dict(mesh.quality(),boundary_loops=len(mesh.boundary_loops()),
                minimum_area_mm2=float(area2.min()/2),minimum_mean_ratio=float(shape.min()),
                worst_face=int(shape.argmin()))


def audit(active, opposite):
    if (active.name==opposite.name or active.hashes!=opposite.hashes or
            (active.first,active.last)!=(opposite.first,opposite.last) or
            not np.array_equal(active.path.points,opposite.path.points)):
        raise ValueError("Need opposite lumina on the same source path and station range.")
    checks = dict(active_self=contacts(active.mesh),opposite_self=contacts(opposite.mesh),
                  between=contacts(active.mesh,opposite.mesh))
    overlaps = [active.first+i for i,(u,v) in enumerate(zip(active.rings,opposite.rings))
                if points_in_poly(u,v).any() or points_in_poly(v,u).any()]
    passed = not overlaps and not any(c["contact_pairs"] for c in checks.values())
    return dict(schema="eonmedimage.track-quality.v1",clinical_validation=False,
                passed=passed,tolerance_mm=EPS_MM,first_station=active.first,
                last_station=active.last,faces_per_interval=2*COUNT,
                active_lumen=active.name,opposite_lumen=opposite.name,
                active_quality=quality(active.mesh),opposite_quality=quality(opposite.mesh),
                checks=checks,overlap_stations=overlaps)
