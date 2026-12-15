"""Explicit planar tear annotation on a fixed LPS sampling frame."""
import numpy as np
from skimage.draw import polygon

from ..label_editor import fingerprint
from .contours import Frame
from .tear_morphometry import load_spec, measure_tears, planar_contour, MAX_VERTICES

SIDE = 401
TOLERANCE_MM = 1e-5


class TearEditor:
    def __init__(self, source):
        self.spec,self.tl,self.fl,self.masks,self.path = load_spec(source)
        self.contours = self.spec.get("contours", {})
        self.report = self._measure(self.contours)
        self.hashes = dict(true_lumen=fingerprint(self.tl),false_lumen=fingerprint(self.fl),
                           tears={k:fingerprint(v) for k,v in self.masks.items()})

    def _measure(self, contours):
        report = measure_tears(self.tl,self.fl,self.masks,path=self.path,contours=contours)
        report["path_index"] = self.spec.get("path_index")
        return report

    def row(self, name):
        if name not in self.masks:
            raise ValueError("Unknown tear.")
        return next(x for x in self.report["tears"] if x["name"]==name)

    def plane(self, name):
        row = self.row(name)
        if row["measurements"] is None:
            raise ValueError("Truncated tear. Load uncropped masks before drawing.")
        normal = row["measurements"]["geometric_tl_to_fl_direction_lps"]
        if normal is None:
            raise ValueError("Coincident contact centroids. No unique annotation direction.")
        n = np.array(normal)
        u = np.eye(3)[np.argmin(np.abs(n))]
        u -= (u@n)*n
        u /= np.linalg.norm(u)
        f = Frame(row["observed_centroid_lps_mm"],u,np.cross(n,u),n)
        return Plane(f,self.tl,self.fl,self.masks[name])

    def confirm(self, name, pixels):
        # Rebuild from the selected source masks, never trust browser world coordinates.
        plane = self.plane(name)
        points, _ = plane.evaluate(pixels)
        candidate = dict(self.contours)
        candidate[name] = dict(points_lps_mm=points.tolist(), reviewed=True,
                               planarity_tolerance_mm=TOLERANCE_MM)
        report = self._measure(candidate)
        self.contours, self.report = candidate,report

    def export(self):
        return dict(schema="eonmedimage.tear-annotation.v1",clinical_validation=False,
                    mask_sha256=self.hashes,contours=self.contours,report=self.report,
                    path_points_lps_mm=None if self.path is None else self.path.points.tolist())


class Plane:
    def __init__(self, frame, tl, fl, tear):
        self.frame = frame
        self.spatial = tl.spatial
        self.shape = tl.shape
        # A physical box about the weighted voxel center includes the full mask.
        limits = []
        for axis in range(3):
            nonempty = np.flatnonzero(tear.data.any(axis=tuple(i for i in range(3) if i!=axis)))
            limits.append([nonempty[0]-.5,nonempty[-1]+.5])
        corners = self.spatial.world(np.array(np.meshgrid(*limits)).reshape(3,-1).T)
        radius = np.max(np.abs((corners-frame.origin) @ np.stack([frame.u,frame.v],axis=1)))
        self.step = float(2.5*radius/SIDE)
        d = (np.arange(SIDE)-(SIDE-1)/2)*self.step
        uv = np.stack(np.meshgrid(d,d),axis=-1)
        idx = np.floor(self.spatial.index(frame.world(uv))+.5).astype(np.intp)
        valid = ((idx>=0)&(idx<tl.shape)).all(axis=-1)
        self.image = np.full((SIDE,SIDE),4,np.uint8)
        loc = tuple(idx[valid].T)
        self.image[valid] = 0
        for code,mask in enumerate((tl,fl,tear),1):
            self.image[valid] += code*mask.data[loc].astype(np.uint8)
        if not np.any(self.image==3):
            raise ValueError("No selected tear samples on the centroid plane.")

    def world(self, pixels):
        return self.frame.world((np.asarray(pixels,float)-(SIDE-1)/2)*self.step)

    def evaluate(self, pixels):
        if not isinstance(pixels,list) or not 3<=len(pixels)<=MAX_VERTICES or any(
            not isinstance(p,list) or len(p)!=2 or any(
                type(x) not in (int,float) or not 0<=x<=SIDE-1 for x in p) for p in pixels):
            raise ValueError("Use 3–256 vertices inside the displayed plane.")
        pts = self.world(pixels)
        idx = self.spatial.index(pts)
        if np.any(idx<-.5) or np.any(idx>=np.asarray(self.shape)-.5):
            raise ValueError("Contour outside image support.")
        metrics = planar_contour(pts,TOLERANCE_MM,self.frame.tangent)
        x,y = np.asarray(pixels).T
        rr,cc = polygon(y,x,shape=self.image.shape)
        if not np.any(self.image[rr,cc]==3):
            raise ValueError("Contour must cover samples of the selected tear.")
        return pts,metrics
