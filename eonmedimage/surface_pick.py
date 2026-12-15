"""Orthographic front-surface selection on a single native label."""
import math
import numpy as np
from .backend import native


def view_geometry(mesh):
    low, high = mesh.points.min(axis=0), mesh.points.max(axis=0)
    return low + (high-low)/2, float(np.linalg.norm(high-low)*.55)


def pick(volume, mesh, label, revision, event):
    """Recompute the ray hit on the server. A click never writes a voxel."""
    if (not isinstance(event, dict) or event.get("revision") != revision
            or set(event) != {"revision","yaw","pitch","x","y"}):
        raise ValueError("Select a point on the current surface.")
    values = [event[k] for k in ("yaw","pitch","x","y")]
    if any(type(v) not in (float,int) or not -10 <= v <= 10 for v in values):
        raise ValueError("Invalid view coordinates.")
    yaw, pitch, x, y = values
    if abs(yaw) > 2*math.pi or abs(pitch) > math.pi/2 or max(abs(x), abs(y)) > 1:
        raise ValueError("Outside the surface view.")
    projected = _project(mesh,yaw,pitch)
    return _hit(volume,mesh,label,projected,mesh.faces,x,y)


def _hit(volume,mesh,label,projected,faces,x,y):
    # Barycentric coordinates in the screen plane, nearest visible triangle.
    a,b,c = projected[faces].transpose(1,0,2)
    u,v = b-a,c-a
    dx,dy = x-a[:,0], y-a[:,1]
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    ok = np.abs(det) > 1e-14
    s = np.divide(dx*v[:,1]-dy*v[:,0],det,out=np.zeros_like(det),where=ok)
    t = np.divide(u[:,0]*dy-u[:,1]*dx,det,out=np.zeros_like(det),where=ok)
    ok &= (s >= -1e-10) & (t >= -1e-10) & (s+t <= 1+1e-10)
    if not ok.any():
        raise ValueError("No surface at this point. Pick inside the silhouette.")
    depth = a[:,2]+s*u[:,2]+t*v[:,2]
    i = int(np.argmax(np.where(ok,depth,-np.inf)))
    hit = np.array([1-s[i]-t[i],s[i],t[i]]) @ mesh.points[faces[i]]
    # Use the hit triangle's native cell neighborhood. Avoid snapping across gaps.
    ijk = volume.spatial.index(hit)
    lo = np.floor(ijk).astype(int)
    candidates = lo + np.indices((2,2,2)).reshape(3,-1).T
    candidates = candidates[np.all((candidates >= 0) & (candidates < volume.shape),axis=1)]
    candidates = candidates[volume.data[tuple(candidates.T)] == label]
    if not len(candidates):
        raise ValueError("No matching label in the sampled cell. Pick another point.")
    world = volume.spatial.world(candidates)
    distances = np.linalg.norm(world-hit,axis=1)
    j = int(np.argmin(distances))
    return dict(label=str(label), hit_lps_mm=hit.tolist(), index_xyz=candidates[j].tolist(),
                center_lps_mm=world[j].tolist(), snap_mm=float(distances[j]))


def _project(mesh,yaw,pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    basis = np.array([[cy,sy,0],[-sy*sp,cy*sp,cp],[sy*cp,-cy*cp,sp]])
    center, radius = view_geometry(mesh)
    projected = (mesh.points-center) @ basis.T / radius
    return projected


def pick_stroke(volume, mesh, label, revision, event):
    """Densify pointer segments and reject the entire drag on a missed ray or jump."""
    if (not isinstance(event,dict) or event.get("revision") != revision
            or set(event)!={"revision","yaw","pitch","trail"}
            or not isinstance(event["trail"],list) or not 1<=len(event["trail"])<=256):
        raise ValueError("Draw a shorter stroke on the current surface.")
    trail = event["trail"]
    if any(not isinstance(p,list) or len(p)!=2 or
           any(type(x) not in (int,float) or not -1<=x<=1 for x in p) for p in trail):
        raise ValueError("Stroke outside surface view.")
    yaw,pitch = event["yaw"],event["pitch"]
    if (type(yaw) not in (int,float) or type(pitch) not in (int,float)
            or not abs(yaw)<=2*math.pi or not abs(pitch)<=math.pi/2):
        raise ValueError("Invalid camera orientation.")
    _,radius = view_geometry(mesh)
    step = .5*float(volume.spatial.spacing.min())/radius
    samples = [trail[0]]
    for a,b in zip(trail,trail[1:]):
        n = math.ceil(math.dist(a,b)/step)
        if len(samples)+n > 256:
            raise ValueError("More than 256 samples. Use a shorter stroke.")
        if n:
            samples.extend(np.linspace(a,b,n+1)[1:])
    projected = _project(mesh,yaw,pitch)
    xy = projected[mesh.faces,:2]
    lo,hi = xy.min(axis=1)-1e-10,xy.max(axis=1)+1e-10
    indices = []
    hits = native.picks(lo,hi,samples) if native is not None else None
    for i,(x,y) in enumerate(samples):
        if hits is None:
            keep = (lo[:,0]<=x)&(hi[:,0]>=x)&(lo[:,1]<=y)&(hi[:,1]>=y)
        else:
            keep = np.asarray(hits[i],dtype=np.intp)
        result = _hit(volume,mesh,label,projected,mesh.faces[keep],x,y)
        point = result["index_xyz"]
        if indices and max(abs(a-b) for a,b in zip(indices[-1],point))>1:
            raise ValueError("Stroke crossed a surface discontinuity. Rotate or shorten it.")
        if not indices or point!=indices[-1]:
            indices.append(point)
    return dict(result,indices_xyz=indices)
