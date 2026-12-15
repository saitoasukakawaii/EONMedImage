"""Session-local navigation and reversible, unreviewed path proposals."""
import numpy as np

from ..label_editor import fingerprint
from ..surface_preview import reconstruct
from .paths import VesselPath
from .section_profile import _profile, _labels, load_spec, REQUIRED, OPTIONAL


class Explorer:
    def __init__(self, spec):
        masks, path, idx, width, step = load_spec(spec, max_voxels=8_000_000)
        self.masks = masks
        self.source = path
        self.path_index = idx
        self.width, self.step = width, step
        self.history = []
        self.hashes = {name: fingerprint(v) for name, v in masks.items()}
        self._layers = None
        self._update(path)

    def _update(self, path):
        # Commit only after every transported frame and station has succeeded.
        planes = {}
        profile = _profile(self.masks, path, self.width, self.step, planes)
        profile["path_index"] = self.path_index
        self.path, self.report, self.planes = path, profile, planes

    def surfaces(self):
        if self._layers is None:
            _, data = _labels(self.masks)
            names = {i:name for i,name in enumerate(REQUIRED + OPTIONAL, 1)
                     if name in self.masks and self.masks[name].data.any()}
            volume = self.masks["true_lumen"].with_data(data, "label")
            self._layers = {names[i]: mesh for i,(mesh,_) in
                            reconstruct(volume, list(names)).items()}
        return self._layers

    def move(self, index, du, dv):
        if type(index) is not int or not 0 <= index < len(self.path.points):
            raise ValueError("Invalid station.")
        if len(self.history) >= 64:
            raise ValueError("Undo or reset before more edits.")
        delta = np.asarray([du,dv], dtype=float)
        if (delta.shape != (2,) or not np.isfinite(delta).all()
                or not 0 < np.linalg.norm(delta) <= self.width):
            raise ValueError("Use a nonzero shift within the requested half width.")
        row = self.report["stations"][index]
        points = self.path.points.copy()
        points[index] += delta @ np.array([row["u_lps"], row["v_lps"]])
        ref = self.masks["true_lumen"]
        xyz = ref.spatial.index(points[index])
        if np.any(xyz < 0) or np.any(xyz > np.asarray(ref.shape)-1):
            raise ValueError("Proposed point lies outside the image.")
        previous = self.path
        self._update(VesselPath(points))
        self.history.append(previous)

    def undo(self):
        if not self.history:
            raise ValueError("No shift to undo.")
        self._update(self.history[-1])
        self.history.pop()

    def reset(self):
        self._update(self.source)
        self.history.clear()

    def export(self):
        return dict(schema="eonmedimage.section-explorer.v1", clinical_validation=False,
                    status="unreviewed_proposal" if self.history else "source_inspection",
                    source_mask_sha256=self.hashes, source_path_index=self.path_index,
                    source_points_lps_mm=self.source.points.tolist(),
                    current_points_lps_mm=self.path.points.tolist(), profile=self.report)


def outline(report, index):
    row = report["stations"][index]
    extent = report["sampled_half_extent_mm"]
    corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])
    return row["origin_lps_mm"] + extent * corners @ np.array([row["u_lps"],row["v_lps"]])


def series(report, name, metric):
    if name not in report["supplied_labels"] or metric not in ("area_mm2","equivalent_diameter_mm"):
        raise ValueError("Unknown section measurement.")
    return [row["measurements"]["labels"][name][metric] if row["status"] == "ok" else None
            for row in report["stations"]]
