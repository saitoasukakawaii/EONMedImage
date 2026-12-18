"""Terminal cuts and reversible port closures on one labelled vascular tree."""
import numpy as np

from skimage.measure import points_in_poly

from ..backend import native
from ..reconstruction import smooth_surface, Surface, _closed_vertex_links, clip_plane


CUT_AXES = {"+X": (1.,0.,0.), "-X": (-1.,0.,0.),
            "+Y": (0.,1.,0.), "-Y": (0.,-1.,0.),
            "+Z": (0.,0.,1.), "-Z": (0.,0.,-1.)}


def terminals(report, inset_mm):
    if not report or type(inset_mm) not in (int,float) or not np.isfinite(inset_mm) or inset_mm<=0:
        raise ValueError("Extract paths and choose a positive inset.")
    ports = []
    for node in report["nodes"]:
        root = node["is_source"]
        if root and node["child_count"]!=1:
            raise ValueError("Source must have a distinct trunk before the first junction.")
        if not root and node["child_count"]:
            continue
        key = "start" if root else "end"
        segment, = [s for s in report["segments"] if s[key]==node["id"]]
        p = np.asarray(segment["points"],float)
        if not root:
            p = p[::-1]
        s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        if inset_mm*1.5 >= s[-1]:
            raise ValueError(f'Shorten inset at node {node["id"]}.')
        # Estimate the terminal axis over multiple steps of the voxel staircase.
        samples = np.array([np.interp(inset_mm*np.array([.5,1.,1.5]),s,x) for x in p.T]).T
        n = samples[0]-samples[2]
        if np.linalg.norm(n)<1e-8:
            raise ValueError("Unresolved terminal direction.")
        n /= np.linalg.norm(n)
        ports.append(dict(id=len(ports)+1,node_id=node["id"],name=node["target"] or "Source",
                          role="inlet" if root else "outlet",origin_lps_mm=samples[1].tolist(),
                          outward_lps=n.tolist()))
    return ports


def _cap(mesh, loop, normal):
    from .contours import signed_area, _validate_polygon

    if len(loop)>2048:
        raise ValueError("Port exceeds the 2048-vertex triangulation limit.")
    u = np.cross(normal,np.eye(3)[np.argmin(abs(normal))])
    u /= np.linalg.norm(u)
    xy = (mesh.points[loop]-mesh.points[loop[0]]) @ np.column_stack([u,np.cross(normal,u)])
    _validate_polygon(xy)
    area = signed_area(xy)
    if area<0:
        loop,xy = loop[::-1],xy[::-1]
    if native is not None:
        f = loop[native.cap(xy)]
    else:
        f = _ears(loop,xy)
    a,b,c = mesh.points[f].transpose(1,0,2)
    signed = np.cross(b-a,c-a) @ normal
    if np.any(signed<=1e-12) or not np.isclose(signed.sum()/2,abs(area),rtol=1e-9):
        raise ValueError("Inconsistent cap orientation. Adjust the inset.")
    return f,abs(float(area))


def _ears(loop,xy):
    # Cut convex ears without discarding collinear vertices shared with the wall.
    def cross(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    ids = np.arange(len(loop))
    triangles = []
    while len(ids)>3:
        ring = xy[ids]
        turn = cross(ring-np.roll(ring,1,axis=0),np.roll(ring,-1,axis=0)-ring)
        for i in np.argsort(-turn):
            if turn[i]<=1e-10:
                raise ValueError("Degenerate cap. Adjust the inset.")
            abc = ids[[(i-1)%len(ids),i,(i+1)%len(ids)]]
            a,b,c = xy[abc]
            inside = ((cross(b-a,ring-a)>=-1e-10) & (cross(c-b,ring-b)>=-1e-10)
                      & (cross(a-c,ring-c)>=-1e-10))
            if inside.sum()==3:
                triangles.append(loop[abc])
                ids = np.delete(ids,i)
                break
        else:
            raise ValueError("Cannot find a valid cap ear.")
    triangles.append(loop[ids])
    return np.array(triangles)


class BranchPorts:
    def __init__(self, editor, inset_mm, *, smoothing_cycles=0, cut_axes=None, exact_cuts=False):
        if type(smoothing_cycles) is not int or not 0<=smoothing_cycles<=10:
            raise ValueError("Choose 0–10 smoothing cycles.")
        if type(exact_cuts) is not bool:
            raise ValueError("exact_cuts must be a boolean.")
        self.exact_cuts = exact_cuts
        self.smoothing_cycles = smoothing_cycles
        self.report = editor.report
        self.inset = inset_mm
        self.ports = terminals(self.report,inset_mm)
        if cut_axes is None:
            cut_axes = {}
        names = {p["name"] for p in self.ports}
        if (not isinstance(cut_axes,dict) or not cut_axes.keys() <= names
                or any(not isinstance(v,str) or v not in CUT_AXES for v in cut_axes.values())
                or (cut_axes and len(names)!=len(self.ports))):
            raise ValueError("Choose a signed LPS axis for each override using unique terminal names.")
        self.cut_axes = cut_axes.copy()
        mesh = editor.mesh()
        if mesh.quality()["components"]!=1:
            raise ValueError("Isolate a single connected vessel label.")
        _closed_vertex_links(mesh)
        for port in self.ports:
            normal = np.array(port["outward_lps"])
            if port["name"] in self.cut_axes:
                axis = self.cut_axes[port["name"]]
                chosen = np.array(CUT_AXES[axis])
                if chosen @ normal <= 1e-8:
                    raise ValueError(f'Cut axis at port {port["id"]} must point outward along the terminal.')
                normal = chosen
                port.update(cut_axis=axis, outward_lps=normal.tolist())
            origin = np.array(port["origin_lps_mm"])
            # Preserve the original offset policy unless the user requests exact planes.
            distance = (mesh.points-origin) @ normal
            if not exact_cuts and np.min(np.abs(distance))<1e-5:
                origin = origin+normal*min(.01*float(editor.mask.spatial.spacing.min()),.01*inset_mm)
            port["origin_lps_mm"] = origin.tolist()
            for node in self.report["nodes"]:
                side = (np.array(node["point_lps_mm"])-origin) @ normal
                if (side if node["id"]==port["node_id"] else -side)<=1e-6:
                    raise ValueError(f'Cut at port {port["id"]} would remove another node or miss its seed.')
            for segment in self.report["segments"]:
                side = (np.asarray(segment["points"])-origin) @ normal
                if port["node_id"] not in (segment["start"],segment["end"]):
                    if np.any(side>=-1e-6):
                        raise ValueError("Cut intersects another centerline segment.")
                else:
                    signs = side[np.abs(side)>1e-6]>0
                    if np.count_nonzero(signs[1:]!=signs[:-1])!=1:
                        raise ValueError("Plane crosses a terminal segment more than once.")
            mesh = clip_plane(mesh,origin,-normal)
            if mesh.quality()["components"]!=1 or len(mesh.boundary_loops())!=port["id"]:
                raise ValueError("Ambiguous cut. Shorten the inset or revise terminal seeds.")
        self.wall = smooth_surface(mesh,smoothing_cycles) if smoothing_cycles else mesh
        self.caps = {}
        loops = mesh.boundary_loops()
        for port in self.ports:
            n = np.array(port["outward_lps"])
            o = np.array(port["origin_lps_mm"])
            matches = [i for i,l in enumerate(loops) if np.max(np.abs((mesh.points[l]-o)@n))<1e-5]
            if len(matches)!=1:
                raise ValueError("Intersecting or ambiguous port planes. Review the seeds.")
            loop = loops.pop(matches[0])
            axes = np.delete(np.eye(3),np.argmax(abs(n)),axis=0)
            if not points_in_poly([o @ axes.T],mesh.points[loop] @ axes.T)[0]:
                raise ValueError("Cut does not surround the terminal path.")
            faces,area = _cap(mesh,loop,n)
            self.caps[port["id"]] = faces
            port.update(area_mm2=area,loop=loop.tolist(),perimeter_mm=float(np.linalg.norm(
                mesh.points[loop]-mesh.points[np.roll(loop,1)],axis=1).sum()))
        closed,_ = self.surface(list(self.caps))
        _closed_vertex_links(closed)
        volume = closed.quality()["signed_volume_mm3"]
        self.volume_change = 0.
        if smoothing_cycles:
            original = Surface(mesh.points,closed.faces)
            previous = original.quality()["signed_volume_mm3"]
            if previous<=0 or abs(volume/previous-1)>.05:
                raise ValueError("Smoothing exceeds 5% volume tolerance. Reduce the cycle count.")
            self.volume_change = volume/previous-1
            from .track_quality import contacts
            if contacts(closed)["contact_pairs"]:
                raise ValueError("Smoothed wall has surface intersections.")
        if volume<=0:
            raise ValueError("Invalid closed orientation.")

    def surface(self, selected):
        if (any(type(i) is not int or i not in self.caps for i in selected)
                or len(set(selected))!=len(selected)):
            raise ValueError("Select distinct known port IDs.")
        faces = [self.wall.faces]+[self.caps[i] for i in sorted(selected)]
        tags = np.repeat([0]+sorted(selected),[len(f) for f in faces])
        mesh = Surface(self.wall.points,np.vstack(faces))
        if len(mesh.boundary_loops())!=len(self.ports)-len(selected):
            raise ValueError("Unexpected boundary count.")
        return mesh,tags
