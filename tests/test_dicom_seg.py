import json
import numpy as np
import pytest

from eonmedimage.io.dicom import read_series
from eonmedimage.io.dicom_seg import exchange
from eonmedimage.io.volume import write_volume

pd = pytest.importorskip("pydicom")
pytest.importorskip("highdicom")


def case(tmp_path, modality="CT"):
    folder = tmp_path / "src"
    folder.mkdir()
    study, series, frame = [pd.uid.generate_uid() for _ in range(3)]
    for z in (2, 0, 1):
        d = pd.Dataset()
        d.file_meta = pd.dataset.FileMetaDataset()
        d.file_meta.TransferSyntaxUID = pd.uid.ExplicitVRLittleEndian
        d.SOPClassUID = getattr(pd.uid, modality + "ImageStorage")
        d.SOPInstanceUID = pd.uid.generate_uid()
        d.StudyInstanceUID, d.SeriesInstanceUID, d.FrameOfReferenceUID = study, series, frame
        d.PatientName, d.PatientID = "Synthetic^Test", "SYNTH"
        d.PatientSex = d.PatientBirthDate = d.AccessionNumber = d.StudyID = ""
        d.StudyDate = d.StudyTime = ""
        d.Modality = modality
        d.Rows, d.Columns = 3, 5
        d.ImageOrientationPatient = [0, 1, 0, -1, 0, 0]
        d.ImagePositionPatient = [10, -4, 7 + 2*z]
        d.PixelSpacing, d.SliceThickness = [0.6, 0.9], 2
        d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
        d.BitsAllocated = d.BitsStored = 16
        d.HighBit, d.PixelRepresentation = 15, 0
        d.PixelData = np.full((3, 5), z, dtype="<u2").tobytes()
        d.save_as(folder / f"{2-z}.dcm", enforce_file_format=True)
    src = read_series(folder)
    arr = np.zeros(src.shape, np.uint16)
    arr[4, 1, 0], arr[0, 2, 2] = 300, 7
    write_volume(src.with_data(arr, "label"), tmp_path / "labels.npz")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(dict(
        source="src", labels="labels.npz", series_uid=series, reviewed_manual=True,
        segments=[dict(value=v, label=f"Region {v}", category=["1", "99TEST", "Category"],
                       type=["2", "99TEST", "Region"]) for v in (300, 7)])))
    return spec, tmp_path / "seg.dcm"


@pytest.mark.parametrize("modality", ["CT", "MR"])
def test_roundtrip(tmp_path, modality):
    spec, out = case(tmp_path, modality)
    report = exchange(spec, out)
    assert report == dict(status="verified", frames=6, segments=2)
    assert exchange(spec, out, verify_only=True) == report
    d = pd.dcmread(out)
    assert d.pixel_array.sum() == 2
    assert np.count_nonzero(d.pixel_array.sum(axis=(1, 2)) == 0) == 4
    with pytest.raises(FileExistsError):
        exchange(spec, out)


@pytest.mark.parametrize("change", ["voxel", "position", "reference", "duplicate", "code"])
def test_reject_tampering(tmp_path, change):
    spec, out = case(tmp_path)
    exchange(spec, out)
    d = pd.dcmread(out)
    groups = d.PerFrameFunctionalGroupsSequence
    if change == "voxel":
        d.PixelData = bytes([d.PixelData[0] ^ 1]) + d.PixelData[1:]
    elif change == "position":
        groups[0].PlanePositionSequence[0].ImagePositionPatient[0] += 1
    elif change == "reference":
        groups[0].DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID = pd.uid.generate_uid()
    elif change == "duplicate":
        groups[1] = groups[0]
    else:
        d.SegmentSequence[0].SegmentedPropertyTypeCodeSequence[0].CodeValue = "3"
    d.save_as(out)
    with pytest.raises(ValueError):
        exchange(spec, out, verify_only=True)


@pytest.mark.parametrize("change", ["review", "mapping", "patient", "grid"])
def test_reject_inputs(tmp_path, change):
    spec, out = case(tmp_path)
    s = json.loads(spec.read_text())
    if change == "review":
        s["reviewed_manual"] = 1
    elif change == "mapping":
        s["segments"][0]["value"] = 7
    else:
        for path in (tmp_path / "src").glob("*.dcm"):
            d = pd.dcmread(path)
            if change == "patient":
                d.PatientID = path.stem
            else:
                d.ImagePositionPatient[0] += 1
            d.save_as(path)
    spec.write_text(json.dumps(s))
    with pytest.raises(ValueError):
        exchange(spec, out)
    assert not out.exists()


def test_single_segment(tmp_path):
    spec, out = case(tmp_path)
    s = json.loads(spec.read_text())
    s["segments"].pop()
    spec.write_text(json.dumps(s))
    src = read_series(tmp_path / "src")
    data = np.zeros(src.shape, np.uint16)
    data[1, 0, 2] = 300
    write_volume(src.with_data(data, "label"), tmp_path / "labels.npz")
    assert exchange(spec, out)["frames"] == 3
    assert exchange(spec, out, verify_only=True)["segments"] == 1
