"""Export reviewed terminal cuts as a MedicalGeometryBundle v1 for EONMesh."""
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

from ..backend import name as backend_name
from ..io.volume import read_volume
from ..vascular.branch_ports import BranchPorts
from ..vascular.path_editor import PathEditor
from .bundle import export_bundle, opening_center


def port_map(branch, inlet):
    """Map original terminal IDs to EONMesh opening IDs and boundary tags."""
    if type(inlet) is not int or inlet not in branch.caps:
        raise ValueError("Select one terminal port as inlet.")
    if any(p["name"] == "Source" for p in branch.report["paths"]):
        raise ValueError("Source is reserved for the root. Rename the target before exporting.")
    rows = []
    outlet = 100
    for port in sorted(branch.ports, key=lambda p: p["id"]):
        pid = port["id"]
        # A point on the cutting plane need not be the mean of the rim vertices.
        center = opening_center(branch.wall.points[port["loop"]])
        rows.append(dict(branch_id=pid, name=port["name"], center_mm=center.tolist(),
                         tag=1 if pid == inlet else outlet))
        if pid != inlet:
            outlet += 1
    rows.sort(key=lambda row: row["center_mm"])
    for i, row in enumerate(rows, 1):
        row["id"] = i
    return rows


def export_branch(directory, branch, inlet, *, max_volume_mm3=1.):
    """Always export the open wall. Preview caps are for VTP only."""
    if not _positive(max_volume_mm3):
        raise ValueError("Choose a finite positive target volume in mm³.")
    operations = ["marching_cubes", "plane_clip"]
    if branch.smoothing_cycles:
        operations.append("taubin_fixed_rims")
    return export_bundle(directory, branch.wall, port_map(branch, inlet),
                         max_volume_mm3=max_volume_mm3, tolerance_mm=1e-8,
                         provenance=operations)


def _wall_hash(branch):
    h = hashlib.sha256()
    for data, dtype in ((branch.wall.points, "<f8"), (branch.wall.faces, "<i8")):
        h.update(len(data).to_bytes(8, "little"))
        h.update(memoryview(np.ascontiguousarray(data, dtype=dtype)).cast("B"))
    return h.hexdigest()


def _review_hash(spec):
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def downloads(branch, inlet, max_volume_mm3):
    """Return the strict v1 ZIP and a separate local replay specification."""
    stream = io.BytesIO()
    with TemporaryDirectory(prefix="eonmed-branch-") as tmp:
        root = export_branch(Path(tmp) / "bundle", branch, inlet, max_volume_mm3=max_volume_mm3)
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root).as_posix())
    spec = replay_spec(branch, inlet, max_volume_mm3)
    return stream.getvalue(), json.dumps(spec, indent=2, allow_nan=False)


def replay_spec(branch, inlet, max_volume_mm3, *, cap_spacing_mm=None, repair=False):
    report = branch.report
    source, = [n for n in report["nodes"] if n["is_source"]]
    name, = [p["name"] for p in branch.ports if p["id"] == inlet]
    spec = dict(coordinate_system="LPS", units="mm", reviewed=True,
                label=int(report["label"]), source_lps_mm=source["point_lps_mm"],
                targets=[dict(name=p["name"], point_lps_mm=p["points"][-1])
                         for p in report["paths"]],
                inset_mm=branch.inset, smoothing_cycles=branch.smoothing_cycles,
                inlet=name, max_volume_mm3=max_volume_mm3, cut_axes=branch.cut_axes,
                exact_cuts=branch.exact_cuts, backend=backend_name,
                source_sha256=report["source_sha256"], wall_sha256=_wall_hash(branch))
    if cap_spacing_mm is not None:
        spec.update(cap_spacing_mm=cap_spacing_mm, repair=repair)
    spec["review_sha256"] = _review_hash(spec)
    return spec


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate key in branch specification.")
    return result


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _positive(value):
    return _finite(value) and value > 0


def _point(value):
    if not isinstance(value, list) or len(value) != 3 or not all(map(_finite, value)):
        raise ValueError("Expected three finite LPS coordinates in mm.")
    return value


def build_from_spec(labels, spec_path, *, capped=False):
    """Reconstruct a reviewed wall for either branch export, with optional replay checks."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    required = {"coordinate_system", "units", "reviewed", "label", "source_lps_mm",
                "targets", "inset_mm", "smoothing_cycles", "inlet", "max_volume_mm3"}
    replay = {"source_sha256", "wall_sha256", "backend", "review_sha256"}
    if capped:
        required.update({"cap_spacing_mm", "repair"})
    if (not isinstance(spec, dict) or set(spec) - {"cut_axes", "exact_cuts"} not in (required, required | replay)
            or spec["reviewed"] is not True or (spec["coordinate_system"], spec["units"]) != ("LPS", "mm")):
        raise ValueError("Expected a reviewed LPS/mm branch specification.")
    if "review_sha256" in spec:
        digest = spec.pop("review_sha256")
        if digest != _review_hash(spec):
            raise ValueError("Replay specification differs from the reviewed settings.")
        if spec["backend"] != backend_name:
            raise ValueError("Replay with the original EONMEDIMAGE_BACKEND or review the wall again.")
    if not isinstance(spec.get("cut_axes", {}), dict):
        raise ValueError("cut_axes must map terminal names to signed LPS axes.")
    if not _positive(spec["inset_mm"]) or not _positive(spec["max_volume_mm3"]):
        raise ValueError("Choose positive inset_mm and max_volume_mm3.")
    if capped and (not _positive(spec["cap_spacing_mm"]) or type(spec["repair"]) is not bool):
        raise ValueError("Choose positive cap_spacing_mm and boolean repair.")
    if not isinstance(spec["targets"], list) or not 1 <= len(spec["targets"]) <= 32:
        raise ValueError("Specify 1–32 named targets.")
    editor = PathEditor(read_volume(labels, "label"), spec["label"])
    if "source_sha256" in spec and spec["source_sha256"] != editor.source_hash:
        raise ValueError("Label volume differs from the reviewed source.")
    editor.set_source(_point(spec["source_lps_mm"]))
    for t in spec["targets"]:
        if not isinstance(t, dict) or set(t) != {"name", "point_lps_mm"}:
            raise ValueError("Each target needs a name and point_lps_mm.")
        if isinstance(t["name"], str) and t["name"].strip() == "Source":
            raise ValueError("Source is reserved for the root.")
        editor.set_target(t["name"], _point(t["point_lps_mm"]))
    editor.extract()
    branch = BranchPorts(editor, spec["inset_mm"], smoothing_cycles=spec["smoothing_cycles"],
                         cut_axes=spec.get("cut_axes"), exact_cuts=spec.get("exact_cuts", False))
    if "wall_sha256" in spec and spec["wall_sha256"] != _wall_hash(branch):
        raise ValueError("Reconstructed wall differs. Check the backend and review the cuts again.")
    matches = [p["id"] for p in branch.ports if p["name"] == spec["inlet"]]
    if len(matches) != 1:
        raise ValueError("Inlet must name exactly one terminal port.")
    return branch, matches[0], spec


def export_spec(labels, spec_path, directory):
    """Build from explicitly reviewed seeds, optionally replaying a workbench export."""
    branch, inlet, spec = build_from_spec(labels, spec_path)
    export_branch(directory, branch, inlet, max_volume_mm3=spec["max_volume_mm3"])
    return port_map(branch, inlet)
