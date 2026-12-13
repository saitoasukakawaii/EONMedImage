import numpy as np
import pytest
from eonmedimage.core.image import Spatial,ImageVolume
from eonmedimage.io.volume import read_volume,write_volume


@pytest.mark.parametrize('suffix',['.nii.gz','.nrrd'])
def test_optional_medical_roundtrip(tmp_path,suffix):
    pytest.importorskip('SimpleITK')
    sp=Spatial([3,4,5],[.75,1.,1.5],[[0,1,0],[1,0,0],[0,0,-1]])
    v=ImageVolume(np.arange(120,dtype=np.int16).reshape(4,5,6),sp)
    p=tmp_path/('test'+suffix); write_volume(v,p); w=read_volume(p)
    np.testing.assert_array_equal(v.data,w.data); assert w.spatial.same(sp)


def test_synthetic_dicom_order_scaling_and_metadata(tmp_path):
    pd=pytest.importorskip('pydicom')
    from pydicom.dataset import FileDataset,FileMetaDataset
    from pydicom.uid import generate_uid,ExplicitVRLittleEndian,CTImageStorage
    from eonmedimage.io.dicom import list_series,read_series
    series,frame,study=generate_uid(),generate_uid(),generate_uid()
    for i in (2,0,1):
        path=tmp_path/f'{2-i}.dcm'; uid=generate_uid()
        meta=FileMetaDataset(); meta.TransferSyntaxUID=ExplicitVRLittleEndian; meta.MediaStorageSOPClassUID=CTImageStorage; meta.MediaStorageSOPInstanceUID=uid
        ds=FileDataset(str(path),{},file_meta=meta,preamble=b'\0'*128)
        ds.SOPClassUID=CTImageStorage; ds.SOPInstanceUID=uid; ds.StudyInstanceUID=study; ds.SeriesInstanceUID=series; ds.FrameOfReferenceUID=frame; ds.Modality='CT'; ds.PatientName='SYNTHETIC^TEST'; ds.PatientID='TEST'
        ds.Rows=3; ds.Columns=4; ds.SamplesPerPixel=1; ds.PhotometricInterpretation='MONOCHROME2'; ds.BitsAllocated=16; ds.BitsStored=16; ds.HighBit=15; ds.PixelRepresentation=1
        ds.ImageOrientationPatient=[0,1,0,-1,0,0]; ds.PixelSpacing=[.8,.5]; ds.ImagePositionPatient=[10,20,30+2*i]; ds.RescaleSlope=2; ds.RescaleIntercept=-100; ds.BurnedInAnnotation='NO'
        ds.PixelData=(np.arange(12,dtype='<i2').reshape(3,4)+10*i).tobytes(); ds.save_as(path,enforce_file_format=True)
    assert list_series(tmp_path)=={series:3}
    v=read_series(tmp_path); assert v.shape==(4,3,3)
    assert v.data[2,1,2]==-48
    np.testing.assert_allclose(v.spatial.world([2,1,2]),[9.2,21,34])
    assert 'Patient' not in repr(v.spatial.to_dict())
    ds=pd.dcmread(tmp_path/'0.dcm'); ds.ImagePositionPatient=[10,20,31.5]; ds.save_as(tmp_path/'0.dcm',enforce_file_format=True)
    with pytest.raises(ValueError,match='irregular'): read_series(tmp_path)
