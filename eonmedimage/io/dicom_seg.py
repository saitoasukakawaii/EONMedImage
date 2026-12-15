"""Local research exchange for reviewed manual binary DICOM segments."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .dicom import _groups, _pydicom, _series_volume
from .volume import read_volume


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _one(items):
    _require(len(items) == 1, "expected a single reference or functional group")
    return items[0]


def _equal(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.allclose(a, b, atol=1e-5, rtol=0)


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate specification key")
    return result


def _inputs(path):
    pd = _pydicom()
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    _require(isinstance(spec, dict) and set(spec) == {
        "source", "series_uid", "labels", "segments", "reviewed_manual"
    } and spec["reviewed_manual"] is True, "reviewed manual segmentation required")
    paths = _groups(path.parent / spec["source"]).get(spec["series_uid"], [])
    _require(len(paths) >= 2, "selected classic series required")
    images = [pd.dcmread(p) for p in paths]
    first = images[0]
    for ds in images:
        _require(ds.SOPClassUID == {"CT": pd.uid.CTImageStorage,
                                    "MR": pd.uid.MRImageStorage}.get(ds.Modality)
                 and ds.SeriesInstanceUID == spec["series_uid"]
                 and all(getattr(ds, k) == getattr(first, k) for k in
                         ("PatientID", "StudyInstanceUID", "FrameOfReferenceUID"))
                 and all(pd.uid.UID(str(getattr(ds, k, ""))).is_valid for k in
                         ("SeriesInstanceUID", "StudyInstanceUID",
                          "FrameOfReferenceUID", "SOPInstanceUID")),
                 "invalid or mixed DICOM source identities")
    source = _series_volume(images)
    normal = source.spatial.direction[:, 2]
    images.sort(key=lambda ds: np.dot(ds.ImagePositionPatient, normal))
    labels = read_volume(path.parent / spec["labels"], "label")
    _require(labels.shape == source.shape and
             _equal(labels.spatial.affine, source.spatial.affine),
             "labels must match the native source grid")
    segments = spec["segments"]
    _require(isinstance(segments, list) and 1 <= len(segments) <= 64
             and labels.data.size * len(segments) <= 256_000_000,
             "unsupported segmentation size")
    for item in segments:
        _require(isinstance(item, dict) and set(item) == {"value", "label", "category", "type"}
                 and type(item["value"]) is int and item["value"] > 0,
                 "explicit positive integer segment values required")
        for key in ("category", "type"):
            code = item[key]
            _require(isinstance(code, list) and len(code) == 3, "coded concept required")
        for value, limit in [(item["label"], 64), *zip(item["category"], (16, 16, 64)),
                             *zip(item["type"], (16, 16, 64))]:
            _require(isinstance(value, str) and value.isascii() and value.isprintable()
                     and 0 < len(value) <= limit and value.strip() == value
                     and "\\" not in value, "invalid segment text")
    values = [s["value"] for s in segments]
    _require(len(set(values)) == len(values) and set(values) ==
             set(np.unique(labels.data).tolist()) - {0}, "segment mapping mismatch")
    return images, labels.data, segments


def _encode(images, data, segments):
    import highdicom as hd
    from pydicom.uid import generate_uid
    from .. import __version__

    descriptions = []
    encoded = np.zeros(data.shape, dtype=np.uint8)
    for index, item in enumerate(segments, 1):
        encoded[data == item["value"]] = index
        descriptions.append(hd.seg.SegmentDescription(
            index, item["label"], hd.sr.CodedConcept(*item["category"]),
            hd.sr.CodedConcept(*item["type"]), "MANUAL"))
    return hd.seg.Segmentation(
        images, encoded.transpose(2, 1, 0), "BINARY", descriptions,
        generate_uid(), 9001, generate_uid(), 1, "EONMedImage",
        "Research", __version__, "LOCAL", omit_empty_frames=False)


def _verify(path, images, data, segments):
    pd = _pydicom()
    ds = pd.dcmread(path)
    first = images[0]
    n = len(images) * len(segments)
    _require(ds.SOPClassUID == pd.uid.SegmentationStorage and ds.Modality == "SEG"
             and ds.SegmentationType == "BINARY" and ds.BitsAllocated == ds.BitsStored == 1
             and ds.NumberOfFrames == len(ds.PerFrameFunctionalGroupsSequence) == n
             and (ds.Rows, ds.Columns) == (first.Rows, first.Columns)
             and ds.SeriesInstanceUID != first.SeriesInstanceUID
             and ds.PatientID == first.PatientID and ds.StudyInstanceUID == first.StudyInstanceUID
             and ds.FrameOfReferenceUID == first.FrameOfReferenceUID,
             "SEG identity or pixel format mismatch")
    by_uid = {im.SOPInstanceUID: z for z, im in enumerate(images)}
    series = _one(ds.ReferencedSeriesSequence)
    refs = series.ReferencedInstanceSequence
    _require(series.SeriesInstanceUID == first.SeriesInstanceUID and
             len(refs) == len(images) and {r.ReferencedSOPInstanceUID for r in refs} == set(by_uid)
             and all(r.ReferencedSOPClassUID == first.SOPClassUID for r in refs),
             "SEG source inventory mismatch")
    shared = _one(ds.SharedFunctionalGroupsSequence)
    _require(_equal(_one(shared.PixelMeasuresSequence).PixelSpacing, first.PixelSpacing)
             and _equal(_one(shared.PlaneOrientationSequence).ImageOrientationPatient,
                        first.ImageOrientationPatient), "SEG orientation or spacing mismatch")
    _require(len(ds.SegmentSequence) == len(segments), "segment count mismatch")
    for i, (desc, item) in enumerate(zip(ds.SegmentSequence, segments), 1):
        _require(desc.SegmentNumber == i and desc.SegmentLabel == item["label"]
                 and desc.SegmentAlgorithmType == "MANUAL", "segment description mismatch")
        for key, seq in (("category", desc.SegmentedPropertyCategoryCodeSequence),
                         ("type", desc.SegmentedPropertyTypeCodeSequence)):
            code = _one(seq)
            _require([code.CodeValue, code.CodingSchemeDesignator, code.CodeMeaning] == item[key],
                     "segment terminology mismatch")
    pixels = ds.pixel_array
    seen = set()
    for frame, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        shared_id = getattr(shared, "SegmentIdentificationSequence", None)
        frame_id = getattr(fg, "SegmentIdentificationSequence", None)
        _require((shared_id is None) != (frame_id is None), "ambiguous segment identification")
        i = _one(shared_id if shared_id is not None else frame_id).ReferencedSegmentNumber
        ref = _one(_one(fg.DerivationImageSequence).SourceImageSequence)
        z = by_uid.get(ref.ReferencedSOPInstanceUID)
        _require(z is not None and ref.ReferencedSOPClassUID == first.SOPClassUID
                 and 1 <= i <= len(segments) and (i, z) not in seen,
                 "unknown or duplicate frame reference")
        seen.add((i, z))
        _require(_equal(_one(fg.PlanePositionSequence).ImagePositionPatient,
                        images[z].ImagePositionPatient), "frame position mismatch")
        _require(np.array_equal(pixels[frame], data[:, :, z].T == segments[i-1]["value"]),
                 "frame voxel mismatch")
    return {"status": "verified", "segments": len(segments), "frames": n}


def exchange(spec, output, *, verify_only=False):
    inputs = _inputs(spec)
    target = Path(output)
    if verify_only:
        return _verify(target, *inputs)
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "seg.dcm"
        _encode(*inputs).save_as(staged, enforce_file_format=True)
        report = _verify(staged, *inputs)
        os.link(staged, target)
    return report
