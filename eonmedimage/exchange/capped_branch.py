"""Closed, tagged VTP and a direct EONMesh surface recipe for reviewed branches."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

from ..io.surface_exchange import _json, _vtp
from ..vascular.port_caps import refined_caps
from .branch_bundle import _positive, build_from_spec, port_map, replay_spec
from .bundle import digest


def _artifacts(branch, inlet, max_volume_mm3, cap_spacing_mm, repair):
    if not _positive(max_volume_mm3) or not _positive(cap_spacing_mm) or type(repair) is not bool:
        raise ValueError("Choose a positive volume and spacing, and a boolean repair option.")
    tags = {p["branch_id"]: p["tag"] for p in port_map(branch, inlet)}
    mesh, ids, ports = refined_caps(branch, cap_spacing_mm)
    for port in ports:
        port["tag"] = tags[port["branch_id"]]
    # Preserve the original ModelFaceIDs for visualization. Only EONMesh
    # translates them to physical boundary tags using the explicit face map.
    face_map = {"0": 3, **{str(key): tag for key, tag in tags.items()}}
    recipe = dict(version=1, units="mm", geometry=dict(
        type="surface", path="geometry/lumen.vtp", face_data="ModelFaceID",
        face_map=face_map, max_volume=max_volume_mm3))
    if repair:
        recipe["repair"] = dict(regions=[10], boundaries=sorted(tags.values()), rings=2,
                                target=.35, passes=2, max_moves=200)
    vtp, _ = _vtp(mesh, int(branch.report["label"]), face_ids=ids)
    replay = replay_spec(branch, inlet, max_volume_mm3, cap_spacing_mm=cap_spacing_mm, repair=repair)
    files = {"geometry/lumen.vtp": vtp, "eonmesh.json": _json(recipe), "replay.json": _json(replay)}
    report = dict(schema="eonmedimage.capped-branch.v1", coordinate_system="LPS", units="mm",
                  clinical_validation=False, label=branch.report["label"], ports=ports,
                  quality=mesh.quality(), wall_face_id=0,
                  sha256={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    files["manifest.json"] = _json(report)
    return files, report


def capped_download(branch, inlet, max_volume_mm3, cap_spacing_mm, repair):
    files, report = _artifacts(branch, inlet, max_volume_mm3, cap_spacing_mm, repair)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return stream.getvalue(), report


def _rebuild(labels, spec_path):
    branch, inlet, spec = build_from_spec(labels, spec_path, capped=True)
    return _artifacts(branch, inlet, spec["max_volume_mm3"], spec["cap_spacing_mm"], spec["repair"])


def export_capped(labels, spec_path, directory):
    root = Path(directory).absolute()
    if root.is_symlink() or root.exists():
        raise FileExistsError(root)
    files, report = _rebuild(labels, spec_path)
    write_artifacts(root, files)
    return report


def write_artifacts(root, files):
    """Publish the internally generated cap files in a fresh directory."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix=".eonmed-capped-") as tmp:
        stage = Path(tmp) / "branch"
        (stage / "geometry").mkdir(parents=True)
        for name, data in files.items():
            path = stage / name
            path.write_bytes(data)
            if digest(path) != hashlib.sha256(data).hexdigest():
                raise ValueError("Capped branch write verification failed.")
        if root.is_symlink() or root.exists():
            raise FileExistsError(root)
        stage.rename(root)


def verify_capped(labels, directory):
    """Regenerate from the local volume without parsing the supplied VTP."""
    root = Path(directory)
    required = {"replay.json", "manifest.json", "geometry", "eonmesh.json", "geometry/lumen.vtp"}
    if (root.is_symlink() or not root.is_dir()
            or any((root / name).is_symlink() for name in required)
            or not (root / "geometry").is_dir()
            or {p.relative_to(root).as_posix() for p in root.rglob("*")} != required
            or not all((root / name).is_file() for name in required - {"geometry"})):
        raise ValueError("Expected a complete capped branch directory without links or extra files.")
    files, report = _rebuild(labels, root / "replay.json")
    check_files(root, files)
    return report


def check_files(root, files):
    for name, data in files.items():
        if digest(root / name) != hashlib.sha256(data).hexdigest():
            raise ValueError(f"Capped branch replay differs at {name}.")
