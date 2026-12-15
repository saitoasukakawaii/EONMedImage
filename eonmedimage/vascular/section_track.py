"""Mask-guided propagation of reviewed-path section edits in transported UV frames."""
import numpy as np
from ..backend import native
from skimage.draw import polygon
from skimage.measure import approximate_polygon
from .contours import single_boundary

from ..reconstruction import Surface
from .contours import _validate_polygon, frames, resample_contour, signed_area
from .section_profile import REQUIRED

COUNT = 32


def _ring(region, step, previous):
    boundary = single_boundary(region, "Need one closed lumen boundary without holes.")
    curve = approximate_polygon(boundary, .35)[:-1, ::-1]
    if not 3 <= len(curve) <= 1024:
        raise ValueError("Boundary outside complexity limits.")
    ring = resample_contour((curve - len(region)//2)*step, COUNT)
    if previous is not None:
        a, b = previous-previous.mean(axis=0), ring-ring.mean(axis=0)
        shift = (native.shift(a,b) if native is not None else
                 min(range(COUNT),key=lambda k: np.linalg.norm(a-np.roll(b,k,axis=0))))
        ring = np.roll(ring,shift,axis=0)
    return ring


class SectionTrack:
    def __init__(self, view, name, first, last):
        if view.history:
            raise ValueError("Restore the reviewed centerline before tracing.")
        if (name not in REQUIRED or type(first) is not int or type(last) is not int
                or not 0 <= first < last < len(view.path.points) or last-first >= 64):
            raise ValueError("Select one lumen and 2–64 consecutive stations.")
        self.name, self.first, self.last = name, first, last
        self.path = view.path
        self.hashes = view.hashes.copy()
        self.path_index = view.path_index
        self.step = view.step
        self.frames = frames(self.path)[first:last+1]
        self.rows = view.report["stations"][first:last+1]
        self.arc = np.array([r["arc_length_mm"] for r in self.rows])
        self.regions = []
        rings = []
        for row in self.rows:
            i = row["index"]
            if row["status"] != "ok":
                raise ValueError(f'Station {i}: {row["status"]}')
            region = view.planes[i] == REQUIRED.index(name)+1
            try:
                rings.append(_ring(region,self.step,rings[-1] if rings else None))
            except ValueError as exc:
                raise ValueError(f"Station {i}: {exc}") from exc
            self.regions.append(region)
        self.base = np.stack(rings)
        self.history = []
        self._build({})

    def _build(self, anchors):
        # Interpolate displacement, preserving local mask geometry between anchors.
        keys = sorted(anchors)
        if native is not None and keys:
            rings = native.propagate(self.base,self.arc,keys,np.stack([anchors[k] for k in keys]))
        else:
            rings = self.base.copy()
        if keys and native is None:
            for j, s in enumerate(self.arc):
                k = np.searchsorted(self.arc[keys], s)
                a, b = keys[max(k-1,0)], keys[min(k,len(keys)-1)]
                t = 0. if a == b else (s-self.arc[a])/(self.arc[b]-self.arc[a])
                rings[j] += (1-t)*anchors[a] + t*anchors[b]
        world = []
        for j,(f,ring,region) in enumerate(zip(self.frames,rings,self.regions)):
            try:
                _validate_polygon(ring)
                if signed_area(ring) <= 0:
                    raise ValueError("Orientation reversal.")
                xy = ring/self.step + len(region)//2
                if np.any(xy<0) or np.any(xy>len(region)-1):
                    raise ValueError("Contour outside sampled region.")
                rr,cc = polygon(xy[:,1],xy[:,0],shape=region.shape)
                if not region[rr,cc].any():
                    raise ValueError("Lost contact with selected lumen.")
            except ValueError as exc:
                raise ValueError(f"Station {j+self.first}: {exc}") from exc
            world.append(f.world(ring))
        # Keep exact handle correspondence, including at edited sections.
        if native is not None:
            faces = native.stitch(len(rings),COUNT)
        else:
            a = np.arange((len(rings)-1)*COUNT)
            b = a + 1 - COUNT*((a+1)%COUNT==0)
            faces = np.vstack([np.c_[a,b,b+COUNT], np.c_[a,b+COUNT,a+COUNT]])
        mesh = Surface(np.vstack(world), faces)
        quality = mesh.quality()
        if quality["components"]!=1 or quality["nonmanifold_edges"] or len(mesh.boundary_loops())!=2:
            raise ValueError("Invalid open surface topology.")
        self.rings, self.mesh, self.anchors = rings, mesh, anchors

    def edit(self, index, uv):
        if type(index) is not int or not self.first <= index <= self.last:
            raise ValueError("Station outside track.")
        ring = np.asarray(uv)
        if (ring.shape != (COUNT,2) or ring.dtype.kind not in "iuf"
                or not np.isfinite(ring).all() or np.max(np.abs(ring)) > self.step*len(self.regions[0])):
            raise ValueError("Invalid section edit.")
        j = index-self.first
        previous = self.anchors
        self._build({**previous,j:ring-self.base[j]})
        self.history = (self.history+[previous])[-16:]

    def undo(self):
        if not self.history:
            raise ValueError("No edits to undo.")
        self._build(self.history[-1])
        self.history.pop()

    def export(self):
        return dict(schema="eonmedimage.section-track.v1", clinical_validation=False,
                    coordinate_system="LPS", units="mm", lumen=self.name,
                    source_path_index=self.path_index, source_mask_sha256=self.hashes,
                    path_points_lps_mm=self.path.points.tolist(), sample_step_mm=self.step,
                    method="arc_linear_uv_displacements_constant_ends",
                    stations=[dict(index=self.first+j, arc_length_mm=float(self.arc[j]),
                                   anchor=j in self.anchors, area_mm2=float(signed_area(ring)),
                                   source_uv_mm=self.base[j].tolist(), uv_mm=ring.tolist(),
                                   points_lps_mm=self.frames[j].world(ring).tolist())
                              for j,ring in enumerate(self.rings)],
                    surface=dict(open_ends=True, points=self.mesh.points.tolist(),
                                 triangles=self.mesh.faces.tolist(), quality=self.mesh.quality()))
