"""Explicit MR velocity DICOM import. No guessed vendor-private scales.

Standard linear RWVM and reconstructed MR Velocity Encoding directions follow
DICOM PS3.3 C.7.6.16.2.11 and C.8.13.5.13. A reviewed legacy sidecar may
specify a stored-pixel mapping only if no standard mapping exists. Input frame
grouping by time/component is explicit; no assumption based on filenames.
"""
from pathlib import Path
import numpy as np
from ..core.image import ImageVolume,Spatial
from ..hemodynamics.flow import FlowSeries
from .dicom import _pydicom

_UNITS={'m/s':1.,'cm/s':.01,'mm/s':.001}


def _sequence(ds,index,name):
    candidates=[]
    groups=getattr(ds,'PerFrameFunctionalGroupsSequence',None)
    shared=getattr(ds,'SharedFunctionalGroupsSequence',None)
    if groups is not None:
        if len(groups)!=int(getattr(ds,'NumberOfFrames',1)): raise ValueError('functional group count mismatch')
        if hasattr(groups[index],name): candidates.append(getattr(groups[index],name))
    if shared is not None:
        if len(shared)!=1: raise ValueError('invalid shared functional groups')
        if hasattr(shared[0],name): candidates.append(getattr(shared[0],name))
    if hasattr(ds,name): candidates.append(getattr(ds,name))
    if len(candidates)>1: raise ValueError('ambiguous repeated DICOM functional group '+name)
    return candidates[0] if candidates else None


def _one(seq,name):
    if seq is None or len(seq)!=1: raise ValueError('exactly one '+name+' required')
    return seq[0]


def _attr(ds,index,seq,key):
    s=_sequence(ds,index,seq)
    return getattr(_one(s,seq),key) if s is not None else getattr(ds,key)


def _unit_direction(v):
    a=np.asarray(v,float)
    if a.shape!=(3,) or not np.isfinite(a).all() or abs(np.linalg.norm(a)-1)>1e-5: raise ValueError('unit LPS encoding direction required')
    return a/np.linalg.norm(a)


def decode_frame(ds,index,pixels,*,calibration=None,direction_lps=None):
    p=np.asarray(pixels,float)
    if p.ndim!=2 or not np.isfinite(p).all(): raise ValueError('finite scalar MR frame required')
    mapping=_sequence(ds,index,'RealWorldValueMappingSequence')
    encoding=_sequence(ds,index,'MRVelocityEncodingSequence')
    if encoding is not None:
        direction=_unit_direction(_one(encoding,'MR velocity encoding').VelocityEncodingDirection)
        if direction_lps is not None and not np.allclose(direction,_unit_direction(direction_lps),atol=1e-5,rtol=0):
            raise ValueError('declared and standard velocity encoding directions conflict')
    elif direction_lps is not None: direction=_unit_direction(direction_lps)
    else: raise ValueError('missing standard or explicitly reviewed velocity direction')
    if mapping is not None:
        if calibration is not None: raise ValueError('do not apply a legacy calibration to standard RWVM')
        valid=[]
        for item in mapping:
            unit=_one(getattr(item,'MeasurementUnitsCodeSequence',None),'RWVM unit')
            if str(unit.CodingSchemeDesignator)!='UCUM' or str(unit.CodeValue) not in _UNITS: continue
            if hasattr(item,'RealWorldValueLUTData'): raise ValueError('nonlinear velocity RWVM unsupported')
            lo=getattr(item,'DoubleFloatRealWorldValueFirstValueMapped',getattr(item,'RealWorldValueFirstValueMapped',None))
            hi=getattr(item,'DoubleFloatRealWorldValueLastValueMapped',getattr(item,'RealWorldValueLastValueMapped',None))
            if lo is None or hi is None: raise ValueError('explicit RWVM stored-value bounds required')
            if float(lo)<=p.min() and p.max()<=float(hi):
                valid.append((float(item.RealWorldValueSlope),float(item.RealWorldValueIntercept),str(unit.CodeValue)))
        if len(valid)!=1: raise ValueError('one unambiguous linear velocity RWVM must cover frame')
        slope,intercept,units=valid[0]; value=(p*slope+intercept)*_UNITS[units]; source='standard_rwvm'
    else:
        if not isinstance(calibration,dict) or calibration.get('reviewed') is not True:
            raise ValueError('reviewed legacy stored-pixel calibration required')
        if set(calibration)-{'reviewed','slope','intercept','units','venc_m_s'}:
            raise ValueError('unknown calibration fields')
        slope,intercept=float(calibration['slope']),float(calibration['intercept']); units=calibration['units']
        if units in _UNITS: value=(p*slope+intercept)*_UNITS[units]
        elif units=='rad':
            from ..hemodynamics.flow import phase_to_velocity
            value=phase_to_velocity(p*slope+intercept,float(calibration['venc_m_s']))
        else: raise ValueError('explicit supported velocity or phase units required')
        source='reviewed_legacy_stored_pixel_mapping'
    if not np.isfinite([slope,intercept]).all() or slope==0 or not np.isfinite(value).all():
        raise ValueError('invalid velocity calibration')
    return value,direction,source


def component_stack(records,*,direction_lps=None,calibration=None,manufacturer=None):
    """Read one reviewed time/component. records contain local path + optional frames.

    Handles classic scalar MR or selected frames of Enhanced MR, uniform
    orthonormal slice geometry only. Output contains no DICOM identifiers.
    """
    pd=_pydicom(); slices=[]; geometry=None; direction=None; sources=set(); seen=set(); frame_uid=None
    for record in records:
        if not isinstance(record,dict) or set(record)-{'path','frames'} or 'path' not in record: raise ValueError('invalid DICOM selection')
        ds=pd.dcmread(record['path'])
        if str(ds.Modality)!='MR' or int(ds.SamplesPerPixel)!=1 or str(ds.PhotometricInterpretation) not in ('MONOCHROME1','MONOCHROME2') or str(getattr(ds,'BurnedInAnnotation','')).upper()=='YES':
            raise ValueError('unsupported MR frame or burned-in annotation')
        if manufacturer is not None and str(getattr(ds,'Manufacturer','')).strip().casefold()!=manufacturer.strip().casefold():
            raise ValueError('reviewed manufacturer differs')
        uid=str(getattr(ds,'FrameOfReferenceUID',''))
        if not uid or (frame_uid is not None and uid!=frame_uid): raise ValueError('missing or inconsistent frame of reference')
        frame_uid=uid
        n=int(getattr(ds,'NumberOfFrames',1)); data=ds.pixel_array
        if n==1 and data.ndim==2: data=data[None]
        if data.shape!=(n,int(ds.Rows),int(ds.Columns)): raise ValueError('unexpected MR pixel dimensions')
        ids=record.get('frames',list(range(n)))
        if not ids or any(type(i)!=int or not 0<=i<n for i in ids) or len(set(ids))!=len(ids): raise ValueError('explicit valid frame selection required')
        for i in ids:
            key=(str(ds.SOPInstanceUID),i)
            if key in seen: raise ValueError('duplicate MR frame')
            seen.add(key)
            orient=np.asarray(_attr(ds,i,'PlaneOrientationSequence','ImageOrientationPatient'),float)
            row,col=map(float,_attr(ds,i,'PixelMeasuresSequence','PixelSpacing'))
            if orient.shape!=(6,) or not np.isfinite(orient).all(): raise ValueError('invalid orientation')
            x,y=orient[:3],orient[3:]; normal=np.cross(x,y)
            # Spatial validates orthonormality and positive spacing.
            g=Spatial([0,0,0],[col,row,1],np.column_stack((x,y,normal)))
            if geometry is not None and not geometry.same(g): raise ValueError('inconsistent component frame geometry')
            geometry=g
            pos=np.asarray(_attr(ds,i,'PlanePositionSequence','ImagePositionPatient'),float)
            if pos.shape!=(3,) or not np.isfinite(pos).all(): raise ValueError('invalid frame position')
            v,d,source=decode_frame(ds,i,data[i],calibration=calibration,direction_lps=direction_lps)
            if direction is not None and not np.allclose(d,direction,atol=1e-5,rtol=0): raise ValueError('mixed velocity encodings in component')
            direction=d; sources.add(source); slices.append((float(pos@normal),pos,v.T))
    if len(slices)<2 or len(sources)!=1: raise ValueError('two or more slices and one calibration source required')
    slices.sort(key=lambda x:x[0]); z=np.array([a[0] for a in slices]); step=float(np.median(np.diff(z)))
    if step<=0 or not np.allclose(np.diff(z),step,atol=1e-4,rtol=1e-4): raise ValueError('irregular or repeated slice positions')
    origin=slices[0][1]
    for k,pos,v in slices:
        if not np.allclose(pos,origin+(k-z[0])*geometry.direction[:,2],atol=1e-3,rtol=0) or v.shape!=slices[0][2].shape:
            raise ValueError('inconsistent slice origin or shape')
    sp=Spatial(origin,[*geometry.spacing[:2],step],geometry.direction)
    return ImageVolume(np.stack([s[2] for s in slices],axis=2),sp),direction,next(iter(sources)),frame_uid


def import_velocity(spec,base):
    """Assemble projections along three explicit independent LPS directions.

    spec.frames is a list of time phases with three component selections;
    review grouping/calibration locally, do not upload raw DICOM or UIDs.
    """
    if spec.get('reviewed') is not True or set(spec)-{'reviewed','times_s','frames','manufacturer'}:
        raise ValueError('reviewed time/component selection required')
    base=Path(base); ref=None; frame_uid=None; frames=[]; methods=set()
    for frame in spec['frames']:
        if len(frame)!=3: raise ValueError('three component selections required')
        vals=[]; dirs=[]
        for item in frame:
            if set(item)-{'records','direction_lps','calibration'}: raise ValueError('invalid component selection')
            records=[{**r,'path':base/r['path']} for r in item['records']]
            v,d,source,uid=component_stack(records,direction_lps=item.get('direction_lps'),calibration=item.get('calibration'),manufacturer=spec.get('manufacturer'))
            if ref is None: ref=v; frame_uid=uid
            if uid!=frame_uid or v.shape!=ref.shape or not v.spatial.same(ref.spatial): raise ValueError('velocity components not on same reviewed physical grid')
            vals.append(v.data); dirs.append(d); methods.add(source)
        D=np.asarray(dirs)
        if np.linalg.cond(D)>5: raise ValueError('ill-conditioned or dependent velocity directions')
        frames.append(np.stack(vals,axis=-1)@np.linalg.inv(D).T)
    if ref is None: raise ValueError('empty flow selection')
    return FlowSeries(np.stack(frames),spec['times_s'],ref.spatial),{'calibration_sources':sorted(methods),'review_required':True,'scope':'standard RWVM or explicitly reviewed legacy scale; no vendor-private inference'}
