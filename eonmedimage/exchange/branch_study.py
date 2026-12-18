"""Compare measured Tet4 quality for several cap spacings on one reviewed wall."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from ..io.surface_exchange import _json
from .branch_bundle import _positive, _review_hash, _unique, build_from_spec, port_map, replay_spec
from .bundle import digest
from .capped_branch import _artifacts, check_files, verify_capped, write_artifacts


SCHEMA = "eonmedimage.branch-study.v1"
DEFAULT_TIMEOUT_S = 120


def _settings(volume, spacings, repair, timeout):
    if (not isinstance(spacings, (list, tuple)) or not 2 <= len(spacings) <= 6
            or not all(map(_positive, spacings)) or len(set(map(float, spacings))) != len(spacings)):
        raise ValueError("Choose 2–6 distinct positive finite cap spacings in mm.")
    if not _positive(volume) or type(repair) is not bool:
        raise ValueError("Expected a positive maximum volume and boolean repair setting.")
    if type(timeout) is not int or not 1 <= timeout <= 1800:
        raise ValueError("Use a per-mesh timeout of 1–1800 seconds.")
    return dict(max_volume_mm3=volume, spacings_mm=list(map(float, spacings)),
                repair=repair, timeout_s=timeout)


def _select(rows):
    def rank(index):
        row = rows[index]
        audit = row["audit"]
        ratios = audit["mean_ratio"]
        return (-ratios["min"], -ratios["p05"], audit["tetrahedra"], row["cap_spacing_mm"])
    return min((i for i, row in enumerate(rows) if row["status"] == "passed"), key=rank, default=None)


def _require_mesher():
    from importlib.util import find_spec
    required = ("eonmesh", "meshio", "vtkmodules", "tetgen", "igl")
    if any(find_spec(name) is None for name in required):
        raise ImportError("Install EONMesh with its vtp extra in this Python environment.")


def _build(root, timeout):
    # TetGen can abort the process or write diagnostic files. Keep the working
    # directory private and never copy process output into the study report.
    env = os.environ.copy()
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep) if p)
    with TemporaryDirectory(dir=root) as scratch:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "eonmesh", "build", "../branch/eonmesh.json", "-o", "../mesh"],
                cwd=scratch, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"EONMesh exceeded the {timeout} s timeout.") from exc
    if result.returncode:
        for reason in (b"inverted tetrahedron", b"degenerate tetrahedron", b"self-intersection",
                       b"mesher did not preserve face markers", b"tagged boundary area changed"):
            if reason in result.stderr.lower():
                raise ValueError(f"EONMesh rejected the mesh ({reason.decode()}).")
        raise ValueError(f"EONMesh build failed with exit code {result.returncode}.")


def _audit(manifest, recipe, mesh):
    from .branch_audit import audit_mesh
    result = audit_mesh(manifest, recipe, mesh)
    ratios = result["mean_ratio"]
    if (result["strict_pass"] is not True or not 0 < ratios["min"] <= ratios["p05"] <= 1+1e-12
            or type(result["tetrahedra"]) is not int or result["tetrahedra"] < 1):
        raise ValueError("Invalid Tet4 quality or topology.")
    return result


def check_handoff(labels, branch_dir, mesh_dir):
    """Check an existing pair without invoking the mesher."""
    manifest = verify_capped(labels, branch_dir)
    recipe = json.loads((Path(branch_dir) / "eonmesh.json").read_bytes(), object_pairs_hook=_unique)
    return _audit(manifest, recipe, Path(mesh_dir))


def _passed(root, spacing, manifest, files):
    check_files(root / "branch", files)
    audit = _audit(manifest, json.loads(files["eonmesh.json"]), root / "mesh")
    return dict(status="passed", cap_spacing_mm=spacing, directory=root.name, audit=audit,
                mesh_manifest_sha256=digest(root / "mesh" / "manifest.json"))


def _trial(parent, name, branch, inlet, spacing, settings):
    volume, repair = settings["max_volume_mm3"], settings["repair"]
    with TemporaryDirectory(dir=parent) as tmp:
        root = Path(tmp) / name
        stage = "caps"
        try:
            files, manifest = _artifacts(branch, inlet, volume, spacing, repair)
            write_artifacts(root / "branch", files)
            stage = "build"
            _build(root, settings["timeout_s"])
            stage = "audit"
            result = _passed(root, spacing, manifest, files)
        except (ValueError, RuntimeError) as exc:
            return dict(status="failed", cap_spacing_mm=spacing, stage=stage, reason=str(exc))
        root.rename(parent / name)
        return result


def _report(settings, inputs, rows):
    best = _select(rows)
    report = dict(schema=SCHEMA, clinical_validation=False, settings=settings,
                  inputs_sha256=digest(inputs), candidates=rows, selected_index=best,
                  selected_directory=rows[best]["directory"] if best is not None else None)
    report["study_sha256"] = _review_hash(report)
    return report


def _study(root, branch, inlet, volume, spacings, repair, timeout):
    settings = _settings(volume, spacings, repair, timeout)
    port_map(branch, inlet)
    _require_mesher()
    root.mkdir()
    inputs = root / "inputs.json"
    inputs.write_bytes(_json(replay_spec(branch, inlet, volume)))
    rows = [_trial(root, f"candidate-{i:02d}", branch, inlet, h, settings)
            for i, h in enumerate(settings["spacings_mm"], 1)]
    report = _report(settings, inputs, rows)
    (root / "study.json").write_bytes(_json(report))
    return report


def export_study(labels, spec_path, directory, spacings, *, timeout=DEFAULT_TIMEOUT_S):
    target = Path(directory).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    branch, inlet, spec = build_from_spec(labels, spec_path, capped=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".eonmed-study-") as tmp:
        root = Path(tmp) / "study"
        report = _study(root, branch, inlet, spec["max_volume_mm3"], spacings, spec["repair"], timeout)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        root.rename(target)
    return report


def study_download(branch, inlet, volume, spacings, repair):
    stream = io.BytesIO()
    with TemporaryDirectory(prefix="eonmed-study-") as tmp:
        root = Path(tmp) / "study"
        report = _study(root, branch, inlet, volume, spacings, repair, DEFAULT_TIMEOUT_S)
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(root).as_posix())
    return stream.getvalue(), report


def _inventory(root, files, directories=()):
    if (root.is_symlink() or not root.is_dir()
            or {p.name for p in root.iterdir()} != set(files) | set(directories)
            or any(p.is_symlink() for p in root.iterdir())
            or any(not (root / name).is_file() for name in files)
            or any(not (root / name).is_dir() for name in directories)):
        raise ValueError("Study inventory differs or contains links.")


def verify_study(labels, directory):
    """Replay all successful candidates and their ranking without re-running TetGen."""
    root = Path(directory)
    path = root / "study.json"
    if root.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Expected a local study directory.")
    report = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise ValueError("Invalid branch study.")
    checksum = report.pop("study_sha256", None)
    if checksum != _review_hash(report):
        raise ValueError("Study checksum differs.")
    data, rows = report["settings"], report["candidates"]
    settings = _settings(data["max_volume_mm3"], data["spacings_mm"], data["repair"], data["timeout_s"])
    if (not isinstance(rows, list) or len(rows) != len(settings["spacings_mm"])
            or not all(isinstance(row, dict) and row.get("status") in ("passed", "failed") for row in rows)):
        raise ValueError("Invalid candidate list.")
    dirs = [f"candidate-{i:02d}" for i, row in enumerate(rows, 1) if row["status"] == "passed"]
    _inventory(root, ["inputs.json", "study.json"], dirs)
    inputs = root / "inputs.json"
    if digest(inputs) != report["inputs_sha256"]:
        raise ValueError("Study inputs differ.")
    branch, inlet, spec = build_from_spec(labels, inputs)
    if spec["max_volume_mm3"] != settings["max_volume_mm3"] or "wall_sha256" not in spec:
        raise ValueError("Study wall or volume settings differ.")
    for i, row in enumerate(rows, 1):
        h = settings["spacings_mm"][i-1]
        if row["cap_spacing_mm"] != h:
            raise ValueError("Candidate spacing differs.")
        if row["status"] == "failed":
            if (set(row) != {"cap_spacing_mm", "status", "stage", "reason"}
                    or row["stage"] not in ("caps", "build", "audit") or not isinstance(row["reason"], str)):
                raise ValueError("Invalid recorded failure.")
            continue
        candidate = root / f"candidate-{i:02d}"
        _inventory(candidate, [], ["branch", "mesh"])
        _inventory(candidate / "branch", ["eonmesh.json", "manifest.json", "replay.json"], ["geometry"])
        _inventory(candidate / "branch" / "geometry", ["lumen.vtp"])
        files, manifest = _artifacts(branch, inlet, spec["max_volume_mm3"], h, settings["repair"])
        if _json(row) != _json(_passed(candidate, h, manifest, files)):
            raise ValueError(f"Candidate {i} differs from the recorded result.")
    report["study_sha256"] = checksum
    if _json(report) != _json(_report(settings, inputs, rows)):
        raise ValueError("Study settings or selection differ from measured quality.")
    return report
