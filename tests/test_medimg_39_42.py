import numpy as np
import pytest
from eonmedimage.core.image import Spatial
from eonmedimage.hemodynamics.flow import FlowSeries
from eonmedimage.hemodynamics.boundary_map import map_patch,native_waveform
from eonmedimage.exchange.cardio_network import tree_from_paths,network_si,native_0d_resistive
from eonmedimage.vascular.paths import VesselPath


def test_flux_map_preserves_target_and_rim():
    p=np.array([[0,0,0],[2,0,0],[2,2,0],[0,2,0],[1,1,0]],float)*1e-3
    f=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    v=np.zeros((2,3,3,3,3)); v[...,2]=.02
    s=FlowSeries(v,[0,.5],Spatial())
    u,r=map_patch(s,p,f,fixed_nodes=[0,1,2,3],max_correction_m_s=.1)
    np.testing.assert_allclose(u[:,:4],0)
    np.testing.assert_allclose(u[:,4,2],.06)
    np.testing.assert_allclose(r['mapped_outward_m3_s'],[8e-8]*2)
    assert r['max_flux_error_m3_s']<1e-14
    with pytest.raises(ValueError,match='correction'):
        map_patch(s,p,f,fixed_nodes=[0,1,2,3],max_correction_m_s=.001)
    native=native_waveform([0,.5],[-8e-8,-4e-8],1.,{'axis':2,'lower':[0,0,0],'upper':[.002,.002,0]})
    assert native['samples']==[[0.,8e-8],[.5,4e-8]]


def make_tree():
    return tree_from_paths([VesselPath([[0,0,0],[0,0,10],[-6,0,18]],[2,2,2]),
                            VesselPath([[0,0,0],[0,0,10],[6,0,18]],[2,2,2])],[2,100])


def test_tree_and_si_reduction():
    b=make_tree(); assert len(b)==3 and b[1].parent==b[0].id and b[2].parent==b[0].id
    net=network_si(b,density=1000.,viscosity=.004,wall={x.id:{'young_pa':1e6,'thickness_mm':.2,'source':'user_assumption'} for x in b})
    R=8*.004*.01/(np.pi*.002**4); L=1000*.01/(np.pi*.002**2); C=2*np.pi*.002**3*.01/(1e6*.0002)
    for x in net['branches']:
        assert x['R_pa_s_m3']==pytest.approx(R); assert x['L_pa_s2_m3']==pytest.approx(L)
        assert x['C_m3_pa']==pytest.approx(C)
        assert x['volume_m3']==pytest.approx(np.pi*.002**2*.01)
    cfg=native_0d_resistive(net,inlet_pressure_pa=1000.,terminal_loads={str(tag):{'R_pa_s_m3':R,'distal_pressure_pa':0.} for tag in [2,100]})
    assert cfg['modules'][0]['P']==pytest.approx(1000/133.322387415)
    assert next(x for x in cfg['modules'] if x['name']==b[0].id)['R']==pytest.approx(R*1e-6/133.322387415)
    assert not net['eoncardio1d_native_import_qualified']


def test_reconvergence_rejected():
    with pytest.raises(ValueError,match='reconverge'):
        tree_from_paths([VesselPath([[0,0,0],[0,0,1],[1,0,2],[0,0,3]],[1]*4),
                         VesselPath([[0,0,0],[0,0,1],[-1,0,2],[0,0,3],[0,0,4]],[1]*5)],[2,100])


def test_standard_rwvm_and_legacy_dicom(tmp_path):
    pd=pytest.importorskip('pydicom')
    from pydicom.dataset import Dataset,FileDataset,FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian,MRImageStorage,generate_uid
    from eonmedimage.io.velocity_dicom import import_velocity,decode_frame
    uid=generate_uid(); frames=[]
    for t in range(2):
        components=[]
        for c in range(3):
            records=[]
            for z in range(2):
                meta=FileMetaDataset(); meta.TransferSyntaxUID=ExplicitVRLittleEndian; meta.MediaStorageSOPClassUID=MRImageStorage; meta.MediaStorageSOPInstanceUID=generate_uid()
                ds=FileDataset(None,{},file_meta=meta,preamble=b'\0'*128)
                ds.SOPClassUID=MRImageStorage; ds.SOPInstanceUID=meta.MediaStorageSOPInstanceUID
                ds.Modality='MR'; ds.Manufacturer='SYNTHETIC'; ds.FrameOfReferenceUID=uid
                ds.Rows=2; ds.Columns=3; ds.SamplesPerPixel=1; ds.PhotometricInterpretation='MONOCHROME2'
                ds.BitsAllocated=16; ds.BitsStored=16; ds.HighBit=15; ds.PixelRepresentation=1
                ds.ImageOrientationPatient=[1,0,0,0,1,0]; ds.ImagePositionPatient=[0,0,z]; ds.PixelSpacing=[1,1]
                ds.PixelData=np.full((2,3),10*(c+1)+t,dtype='<i2').tobytes()
                enc=Dataset(); enc.VelocityEncodingDirection=np.eye(3)[c].tolist(); ds.MRVelocityEncodingSequence=[enc]
                rw=Dataset(); rw.RealWorldValueFirstValueMapped=-100; rw.RealWorldValueLastValueMapped=100
                rw.RealWorldValueSlope=.5; rw.RealWorldValueIntercept=-1.
                unit=Dataset(); unit.CodingSchemeDesignator='UCUM'; unit.CodeValue='cm/s'; unit.CodeMeaning='centimeter per second'
                rw.MeasurementUnitsCodeSequence=[unit]; ds.RealWorldValueMappingSequence=[rw]
                path=tmp_path/f'{t}-{c}-{z}.dcm'; pd.dcmwrite(path,ds,enforce_file_format=True)
                records.append({'path':path.name})
            components.append({'records':records})
        frames.append(components)
    s,report=import_velocity({'reviewed':True,'times_s':[0,.5],'frames':frames,'manufacturer':'SYNTHETIC'},tmp_path)
    np.testing.assert_allclose(s.velocity[0,0,0,0],[.04,.09,.14])
    np.testing.assert_allclose(s.velocity[1,0,0,0],[.045,.095,.145])
    assert s.velocity.shape==(2,3,2,2,3) and report['calibration_sources']==['standard_rwvm']
    # Enhanced functional-group mapping uses exactly the same stored-value rule.
    d=pd.dcmread(tmp_path/'0-0-0.dcm'); fg=Dataset()
    fg.RealWorldValueMappingSequence=d.RealWorldValueMappingSequence
    fg.MRVelocityEncodingSequence=d.MRVelocityEncodingSequence
    del d.RealWorldValueMappingSequence; del d.MRVelocityEncodingSequence
    d.NumberOfFrames=1; d.PerFrameFunctionalGroupsSequence=[fg]
    x,vec,_=decode_frame(d,0,np.array([[10]])); np.testing.assert_allclose(x,.04)
    np.testing.assert_allclose(vec,[1,0,0])
    del d.PerFrameFunctionalGroupsSequence
    x,_,src=decode_frame(d,0,np.array([[10]]),direction_lps=[1,0,0],
        calibration={'reviewed':True,'slope':.1,'intercept':0.,'units':'m/s'})
    assert src=='reviewed_legacy_stored_pixel_mapping'; np.testing.assert_allclose(x,1.)
