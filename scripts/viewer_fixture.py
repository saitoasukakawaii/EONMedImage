"""Generate synthetic native-grid exchange files in a fresh directory."""
import argparse
import json
from pathlib import Path

import numpy as np
from pydicom import Dataset, uid
from pydicom.dataset import FileMetaDataset

from eonmedimage import ImageVolume, Spatial
from eonmedimage.io.dicom_seg import exchange
from eonmedimage.io.volume import write_volume
from eonmedimage.io.volume_exchange import export


def generate(root, vti=False):
    root.mkdir()
    source = root / "dicom"
    source.mkdir()
    study, series, frame = [uid.generate_uid() for _ in range(3)]
    # x points along +P, y along -L. Non-square, anisotropic, reverse filenames.
    grid = Spatial([10, -4, 7], [.9, .6, 2], [[0,-1,0],[1,0,0],[0,0,1]])
    labels = np.zeros((9, 7, 5), np.uint16)
    labels[1:4, 2:5, :2] = 300
    labels[6:8, 1:3, 3:] = 7
    for z in range(5):
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = uid.ExplicitVRLittleEndian
        ds.SOPClassUID, ds.SOPInstanceUID = uid.CTImageStorage, uid.generate_uid()
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.PatientName, ds.PatientID = "Synthetic^Viewer", "VIEWER"
        ds.PatientSex = ds.PatientBirthDate = ds.AccessionNumber = ""
        ds.StudyID, ds.StudyDate, ds.StudyTime = "1", "20000101", "120000"
        ds.Modality, ds.SeriesDescription = "CT", "Synthetic viewer fixture"
        ds.SeriesNumber, ds.InstanceNumber = 1, z + 1
        ds.Rows, ds.Columns = 7, 9
        ds.ImageOrientationPatient = [0, 1, 0, -1, 0, 0]
        ds.ImagePositionPatient = [10, -4, 7 + 2*z]
        ds.PixelSpacing, ds.SliceThickness = [.6, .9], 2
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 0
        ds.RescaleIntercept, ds.RescaleSlope = 0, 1
        ds.PixelData = np.full((7, 9), 100 + z, dtype="<u2").tobytes()
        ds.save_as(source / f"{4-z}.dcm", enforce_file_format=True)
    volume = ImageVolume(labels, grid, "label")
    write_volume(volume, root / "labels.npz")
    spec = root / "spec.json"
    spec.write_text(json.dumps(dict(
        source="dicom", labels="labels.npz", series_uid=series, reviewed_manual=True,
        segments=[dict(value=v, label=f"Region {v}", category=["1","99TEST","Category"],
                       type=[str(v),"99TEST","Region"]) for v in (300, 7)])))
    exchange(spec, source / "seg.dcm")
    export(volume, ["nrrd", "nifti"] + (["vti"] if vti else []), root / "bundle",
           max_geometry_error_mm=1e-5, reviewed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--vti", action="store_true")
    args = parser.parse_args()
    generate(args.directory, args.vti)
