"""Explicit planar tear annotation on an adjustable LPS sampling frame."""
import numpy as np
from scipy.ndimage import map_coordinates
from ..io.volume import read_volume
from skimage.draw import polygon

from ..label_editor import fingerprint
from .contours import Frame
from .tear_morphometry import load_spec, measure_tears, planar_contour, MAX_VERTICES

DEFAULT_POSE = (0., 0., 0.)
PALETTE = np.array([[20,40,58],[35,172,159],[232,116,78],[242,194,73],[132,56,116]], np.uint8)
SIDE = 401
TOLERANCE_MM = 1e-5


class TearEditor:
    def __init__(self, source, intensity_path=None):
        self.spec,self.tl,self.fl,self.masks,self.path = load_spec(source)
        self.contours = self.spec.get("contours", {})
        self.report = self._measure(self.contours)
        self.intensity = read_volume(intensity_path) if intensity_path else None
        self.views = {}
        self.intensity_hash = None
        if self.intensity is not None:
            if self.intensity.shape != self.tl.shape or not self.intensity.spatial.same(self.tl.spatial):
                raise ValueError("CTA and reviewed masks must share the same voxel grid.")
            self.intensity_hash = fingerprint(self.intensity)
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

    def plane(self, name, pose=DEFAULT_POSE):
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
        if len(pose)!=3 or not np.isfinite(pose).all() or max(abs(x) for x in pose[:2])>90:
            raise ValueError("Expected two tilts within ±90 degrees and a finite offset.")
        a,b = np.deg2rad(pose[:2])
        v = np.cross(n,u)
        v,n = np.cos(a)*v+np.sin(a)*n, np.cos(a)*n-np.sin(a)*v
        u,n = np.cos(b)*u-np.sin(b)*n, np.cos(b)*n+np.sin(b)*u
        if abs(pose[2]) > np.linalg.norm(self.tl.spatial.spacing * self.tl.shape):
            raise ValueError("Offset exceeds image extent.")
        f = Frame(row["observed_centroid_lps_mm"]+pose[2]*n,u,v,n)
        return Plane(f,self.tl,self.fl,self.masks[name])

    def confirm(self, name, pixels, pose=DEFAULT_POSE):
        # Rebuild from the selected source masks, never trust browser world coordinates.
        plane = self.plane(name, pose)
        points, _ = plane.evaluate(pixels)
        candidate = dict(self.contours)
        candidate[name] = dict(points_lps_mm=points.tolist(), reviewed=True,
                               planarity_tolerance_mm=TOLERANCE_MM)
        report = self._measure(candidate)
        f = plane.frame
        self.views[name] = dict(tilt_u_deg=float(pose[0]), tilt_v_deg=float(pose[1]),
                                offset_mm=float(pose[2]), origin_lps_mm=f.origin.tolist(),
                                u_lps=f.u.tolist(), v_lps=f.v.tolist(), normal_lps=f.tangent.tolist(),
                                step_mm=plane.step, intensity_sha256=self.intensity_hash)
        self.contours, self.report = candidate,report

    def inspection(self):
        return dict(self.export(), session_confirmed_planes=self.views)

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
        self.masks = tl, fl, tear
        d = (np.arange(SIDE)-(SIDE-1)/2)*self.step
        self.uv = np.stack(np.meshgrid(d,d),axis=-1)
        self.image, self.indices = self._sample(frame)
        if not np.any(self.image==3):
            raise ValueError("No selected tear samples on this plane.")

    def _sample(self, frame):
        coords = self.spatial.index(frame.world(self.uv))
        idx = np.floor(coords+.5).astype(np.intp)
        valid = ((idx>=0)&(idx<self.shape)).all(axis=-1)
        labels = np.full((SIDE,SIDE),4,np.uint8)
        loc = tuple(idx[valid].T)
        labels[valid] = 0
        for code,mask in enumerate(self.masks,1):
            labels[valid] += code*mask.data[loc].astype(np.uint8)
        return labels, coords

    def intensities(self, intensity, coords):
        if intensity.shape!=self.shape or not self.spatial.same(intensity.spatial):
            raise ValueError("Inconsistent intensity grid.")
        return map_coordinates(intensity.data, coords.transpose(2,0,1),
                               order=1, mode="nearest", output=np.float64)

    def views(self, intensity=None, level=200., width=700., opacity=.4):
        """UV drawing plane and UN/VN reference planes with a common physical scale."""
        if not np.isfinite([level,width,opacity]).all() or width<=0 or not 0<=opacity<=1:
            raise ValueError("Invalid display window or opacity.")
        f = self.frame
        for frame in (f, Frame(f.origin,f.u,f.tangent,-f.v), Frame(f.origin,f.v,f.tangent,f.u)):
            labels, coords = (self.image,self.indices) if frame is f else self._sample(frame)
            rgb = PALETTE[labels]
            if intensity is not None:
                values = self.intensities(intensity, coords)
                gray = np.clip((values-level)/width + .5, 0., 1.)[...,None]*255
                alpha = np.where(labels==4,1.,np.where(labels==0,0.,opacity))[...,None]
                rgb = np.rint(gray*(1-alpha)+rgb*alpha).astype(np.uint8)
            yield rgb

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
