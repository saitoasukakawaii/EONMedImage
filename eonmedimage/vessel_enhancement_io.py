"""Reviewed local vessel enhancement specifications and source-grid output."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .io.volume import read_volume, write_volume
from .io.volume_exchange import compare_volumes
from .label_editor import fingerprint
from .vessel_enhancement import _selection, candidate_mask, enhance


def _destination(path):
    out = Path(path).absolute()
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("a new output directory under an existing parent is required")
    return out


def _extra_suffix(extra_format):
    if extra_format is None:
        return None
    formats = {"nifti": ".nii.gz", "nrrd": ".nrrd", "mha": ".mha"}
    if not isinstance(extra_format, str) or extra_format not in formats:
        raise ValueError("extra_format must be nifti, nrrd or mha")
    return formats[extra_format]


def save_result(output_dir, result, *, low, high, seeds_lps_mm=None, extra_format=None):
    """Stage ordinary volume files with the same xyz indexing and LPS geometry."""
    out = _destination(output_dir)
    suffix = _extra_suffix(extra_format)
    low, high, seeds = _selection(low, high, seeds_lps_mm)
    mask = candidate_mask(result, low=low, high=high, seeds_lps_mm=seeds)
    # uint8 also supports opening with the label editor's default label dictionary.
    candidate = mask.with_data(mask.data.astype(np.uint8))
    count = int(mask.data.sum())
    report = {
        "schema": "eonmedimage.vessel-enhancement.v1",
        "status": "UNREVIEWED_CANDIDATE", "clinical_validation": False,
        "source_sha256": result.source_sha256, "roi_sha256": result.roi_sha256,
        "shape_xyz": list(mask.shape), "spatial": mask.spatial.to_dict(),
        "sigmas_mm": list(result.sigmas_mm), "gamma": result.gamma, "polarity": result.polarity,
        "low": low, "high": high, "seeds_lps_mm": seeds, "connectivity": 6,
        "candidate_voxels": count, "candidate_volume_mm3": count*float(np.prod(mask.spatial.spacing)),
        "peak_response": float(result.response.data.max()), "extra_format": extra_format, "artifacts": {},
    }
    with TemporaryDirectory(dir=out.parent, prefix=".vessel-") as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        for name, volume in (("response", result.response), ("scale_mm", result.scale_mm),
                             ("candidate", candidate)):
            filename = name + ".npz"
            write_volume(volume, stage/filename)
            report["artifacts"][name] = dict(file=filename, kind=volume.kind,
                                              volume_sha256=fingerprint(volume))
            if suffix:
                copy = stage/(name + suffix)
                write_volume(volume, copy)
                audit = compare_volumes(volume, read_volume(copy, volume.kind),
                                        max_geometry_error_mm=.001)
                report["artifacts"][name]["medical_copy"] = dict(file=copy.name, roundtrip=audit)
        (stage/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
        stage.rename(_destination(out))
    return report


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate vessel enhancement key")
    return values


def run_spec(spec_path, output_dir):
    path = Path(spec_path).resolve()
    spec = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    required = {"image", "sigmas_mm", "polarity", "gamma", "low", "high",
                "coordinate_system", "units", "reviewed"}
    optional = {"roi", "seeds_lps_mm", "extra_format"}
    if (not isinstance(spec, dict) or not required <= set(spec) <= required | optional
            or spec["reviewed"] is not True or (spec["coordinate_system"], spec["units"]) != ("LPS", "mm")
            or any(not isinstance(spec[k], str) or not spec[k].strip() for k in ("image", "roi") if k in spec)):
        raise ValueError("explicit reviewed LPS/mm vessel enhancement specification required")
    out = _destination(output_dir)
    _extra_suffix(spec.get("extra_format"))
    selection = dict(low=spec["low"], high=spec["high"], seeds_lps_mm=spec.get("seeds_lps_mm"))
    _selection(**selection)
    image = read_volume(path.parent/spec["image"])
    roi = read_volume(path.parent/spec["roi"], "mask") if "roi" in spec else None
    result = enhance(image, sigmas_mm=spec["sigmas_mm"], polarity=spec["polarity"],
                     gamma=spec["gamma"], roi=roi)
    return save_result(out, result, extra_format=spec.get("extra_format"), **selection)
