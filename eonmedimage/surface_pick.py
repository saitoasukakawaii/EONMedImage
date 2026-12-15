"""Orthographic front-surface selection on a single native label."""
import math
import numpy as np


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
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    basis = np.array([[cy,sy,0],[-sy*sp,cy*sp,cp],[sy*cp,-cy*cp,sp]])
    center, radius = view_geometry(mesh)
    projected = (mesh.points-center) @ basis.T / radius
    # Barycentric coordinates in the screen plane. The largest depth faces the viewer.
    a,b,c = projected[mesh.faces].transpose(1,0,2)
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
    hit = np.array([1-s[i]-t[i],s[i],t[i]]) @ mesh.points[mesh.faces[i]]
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
