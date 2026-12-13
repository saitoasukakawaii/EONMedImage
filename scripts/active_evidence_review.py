"""Offline, source-complete evidence archive for the segmented synthetic ring.

No solver launch, no scheduler access, no patient-data transfer. A matching
manifest proves internal consistency, not authenticity without an external hash.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

SCHEMA = "eonmedimage.native-active-offline-evidence"
SOURCE_DIRS = ("mesh", "ale", "native")
SOURCE_FILES = ("fixture.json", "crosswalk.json")
RESULT_FILES = {
    "ledger.jsonl", "replay.ok", "journal-source.json",
    "active-receipt.json", "torsion-receipt.json",
}
PHASE = re.compile(r"state_rank[0-9]+\.jsonl\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path):
    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key: " + str(path))
        return result

    def bad(value):
        raise ValueError("nonfinite JSON: " + str(path))

    return json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=pairs, parse_constant=bad)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or unsafe regular file: " + str(path))
    return path


def _directory(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("missing or unsafe directory: " + str(path))
    return path


def _inventory(root):
    """Enumerate exact relative filenames; reject links and special files."""
    _directory(root)
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in evidence: " + str(path))
        if path.is_dir():
            continue
        _regular(path)
        result[path.relative_to(root).as_posix()] = _sha(path)
    return result


def _result_names(root):
    _directory(root)
    phases = {p.name for p in root.iterdir() if PHASE.fullmatch(p.name)}
    if not phases:
        raise ValueError("missing distributed phase evidence")
    return RESULT_FILES | phases


def _check_inputs(root):
    _directory(root)
    if {p.name for p in root.iterdir()} != set(SOURCE_DIRS + SOURCE_FILES):
        raise ValueError("incomplete or extra source archive entries")
    for name in SOURCE_DIRS:
        if not _inventory(root / name):
            raise ValueError("empty source directory: " + name)
    for name in SOURCE_FILES:
        _regular(root / name)
    fixture = _json(root / "fixture.json")
    if (fixture.get("schema") != "eonmedimage.synthetic-native-0d1d3d"
            or type(fixture.get("version")) is not int
            or fixture["version"] != 1 or fixture.get("reviewed") is not True):
        raise ValueError("only the reviewed synthetic native fixture is supported")


def _check_results(root):
    names = _result_names(root)
    if {p.name for p in root.iterdir()} != names:
        raise ValueError("incomplete or extra archived result entries")
    for name in names:
        _regular(root / name)


def _payload(root):
    _check_inputs(root / "inputs")
    _check_results(root / "results")
    return {**{"inputs/" + k: v for k, v in _inventory(root / "inputs").items()},
            **{"results/" + k: v for k, v in _inventory(root / "results").items()}}


def _replay(inputs, results):
    """Re-run both existing independent raw-data audits in a scratch directory.

    Recompute the complete periodic-state gate before invoking the torsion
    audit; neither archived receipt is an oracle. Never overwrite originals.
    """
    from active_cycle_audit import audit as active_audit
    from active_torsion_audit import audit as torsion_audit

    original_active = _json(results / "active-receipt.json")
    original_torsion = _json(results / "torsion-receipt.json")
    with tempfile.TemporaryDirectory(prefix="medimg-offline-review-") as tmp:
        work = Path(tmp) / "results"
        work.mkdir()
        for name in _result_names(results) - {"active-receipt.json",
                                              "torsion-receipt.json"}:
            shutil.copyfile(results / name, work / name)
        with contextlib.redirect_stdout(io.StringIO()):
            active_audit(inputs, work)
            active = _json(work / "active-receipt.json")
            if _canonical(active) != _canonical(original_active):
                raise ValueError("archived active receipt differs from raw replay")
            torsion_audit(inputs, work)
            torsion = _json(work / "torsion-receipt.json")
            if _canonical(torsion) != _canonical(original_torsion):
                raise ValueError("archived torsion receipt differs from raw replay")
    return {
        "full_state_periodic_converged": active["periodic_qualification"]["converged"],
        "rotation_gate_passed": torsion["rotation_gate_passed"],
        "passed": torsion["passed"],
        "accepted_complete_cycles": active["accepted_complete_cycles"],
        "max_abs_axial_rotation_rad": torsion["max_abs_axial_rotation_rad"],
    }


def verify(archive_root, *, expected_manifest_sha256=None, require_stable=False):
    root = Path(archive_root)
    _directory(root)
    if {p.name for p in root.iterdir()} != {"inputs", "results", "manifest.json"}:
        raise ValueError("incomplete or extra evidence archive entries")
    manifest_path = _regular(root / "manifest.json")
    before = _sha(manifest_path)
    if expected_manifest_sha256 is not None:
        if not HEX.fullmatch(expected_manifest_sha256) or before != expected_manifest_sha256:
            raise ValueError("external manifest SHA-256 mismatch")
    manifest = _json(manifest_path)
    if (set(manifest) != {"schema", "version", "files"}
            or manifest["schema"] != SCHEMA
            or type(manifest["version"]) is not int or manifest["version"] != 1
            or not isinstance(manifest["files"], dict)
            or any(not isinstance(h, str) or not HEX.fullmatch(h)
                   for h in manifest["files"].values())):
        raise ValueError("invalid evidence manifest")
    if manifest["files"] != _payload(root):
        raise ValueError("evidence inventory or SHA-256 mismatch")
    report = _replay(root / "inputs", root / "results")
    if before != _sha(manifest_path) or manifest["files"] != _payload(root):
        raise ValueError("evidence changed during replay")
    report = {**report, "manifest_sha256": before,
              "externally_anchored": expected_manifest_sha256 is not None,
              "raw_replay_verified": True}
    if require_stable and report["passed"] is not True:
        raise ValueError("reviewed circumferential periodic qualification not met")
    return report


def archive(inputs, results, destination):
    """Snapshot the exact verified inputs and raw outputs, then publish once."""
    inputs, results, destination = map(Path, (inputs, results, destination))
    _directory(inputs)
    names = _result_names(results)
    # Never place a new archive inside either live evidence tree.
    target = destination.resolve()
    if any(target == p.resolve() or target.is_relative_to(p.resolve())
           for p in (inputs, results)):
        raise ValueError("archive destination must be outside source evidence")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".medimg-evidence-", dir=destination.parent))
    try:
        (stage / "inputs").mkdir()
        (stage / "results").mkdir()
        for name in SOURCE_DIRS:
            source = inputs / name
            expected = _inventory(source)
            if not expected:
                raise ValueError("empty source directory: " + name)
            shutil.copytree(source, stage / "inputs" / name)
            if _inventory(stage / "inputs" / name) != expected:
                raise ValueError("source changed during snapshot")
        for name in SOURCE_FILES:
            source = _regular(inputs / name)
            expected = _sha(source)
            copied = stage / "inputs" / name
            shutil.copyfile(source, copied)
            if _sha(copied) != expected:
                raise ValueError("source changed during snapshot")
        for name in sorted(names):
            source = _regular(results / name)
            expected = _sha(source)
            copied = stage / "results" / name
            shutil.copyfile(source, copied)
            if _sha(copied) != expected:
                raise ValueError("result changed during snapshot")
        if names != _result_names(results):
            raise ValueError("distributed result set changed during snapshot")
        manifest = {"schema": SCHEMA, "version": 1, "files": _payload(stage)}
        (stage / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        report = verify(stage)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        os.rename(stage, destination)
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("archive")
    a.add_argument("inputs", type=Path)
    a.add_argument("results", type=Path)
    a.add_argument("destination", type=Path)
    v = sub.add_parser("verify")
    v.add_argument("archive", type=Path)
    v.add_argument("--expected-manifest-sha256")
    v.add_argument("--require-stable", action="store_true")
    args = p.parse_args()
    report = (archive(args.inputs, args.results, args.destination)
              if args.command == "archive" else
              verify(args.archive, expected_manifest_sha256=args.expected_manifest_sha256,
                     require_stable=args.require_stable))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
