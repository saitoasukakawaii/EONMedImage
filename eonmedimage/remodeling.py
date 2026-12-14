"""Reviewed two-phase rigid alignment and native-grid dissection remodeling.

All transforms map fixed/baseline LPS millimetres to moving/follow-up LPS
millimetres. Neither registration nor label differences imply clinical
validation or tissue displacement.
"""
import json
import math
from pathlib import Path

import numpy as np

from .core.image import ImageVolume, Spatial
from .io.volume import read_volume
from .label_editor import fingerprint
from .vascular.paths import VesselPath
from .vascular.longitudinal_profile import longitudinal_profile, TARGETS
from .vascular.section_profile import REQUIRED, OPTIONAL, MAX_STATIONS, _json, _positive

MAX_VOXELS = 8_000_000
MAX_LANDMARKS = 256
CHUNK = 65536


def _number(x, name):
    if (isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,float,np.integer,np.floating))
            or not math.isfinite(x)):
        raise ValueError("finite numeric "+name+" required")
    return float(x)


def _rigid(matrix):
    a = np.asarray(matrix)
    if a.shape!=(4,4) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("finite 4x4 fixed-to-moving rigid transform required")
    a = a.astype(float)
    q = a[:3,:3]
    if (not np.array_equal(a[3],[0.,0.,0.,1.])
            or not np.allclose(q.T@q,np.eye(3),rtol=0,atol=1e-8)
            or not np.isclose(np.linalg.det(q),1.,rtol=0,atol=1e-8)):
        raise ValueError("proper rigid transform required; scale, shear and reflection rejected")
    return a


def _apply(a, points):
    return np.asarray(points,float)@a[:3,:3].T+a[:3,3]


def _inside(index, shape):
    bound = np.asarray(shape)-1
    tol = 64*np.finfo(float).eps*max(1.,float(bound.max()))
    return np.isfinite(index).all(axis=-1) & np.all((index>=-tol)&(index<=bound+tol),axis=-1)


def _pairs(rows, fixed, moving):
    if not isinstance(rows,list) or not 3<=len(rows)<=MAX_LANDMARKS:
        raise ValueError("3 to 256 explicitly paired landmarks required")
    names=[]; x=[]; y=[]
    for row in rows:
        if (not isinstance(row,dict) or set(row)!={"id","fixed_lps_mm","moving_lps_mm"}
                or not isinstance(row["id"],str) or not row["id"].strip() or len(row["id"])>128):
            raise ValueError("named paired LPS landmarks required")
        names.append(row["id"])
        for key,out in (("fixed_lps_mm",x),("moving_lps_mm",y)):
            v=np.asarray(row[key])
            if v.shape!=(3,) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
                raise ValueError("finite landmark LPS point required")
            out.append(v.astype(float))
    if len(set(names))!=len(names):
        raise ValueError("duplicate landmark IDs")
    x,y=np.asarray(x),np.asarray(y)
    for points,volume in ((x,fixed),(y,moving)):
        if not _inside(volume.spatial.index(points),volume.shape).all():
            raise ValueError("landmark outside native voxel-center support")
        distances=np.linalg.norm(points[:,None]-points[None,:],axis=-1)
        if np.any(distances[np.triu_indices(len(points),1)]<=1e-6):
            raise ValueError("duplicate landmark positions")
        s=np.linalg.svd(points-points.mean(axis=0),compute_uv=False)
        if not np.isfinite(s).all() or s[1]<=max(1e-6,s[0]*1e-8):
            raise ValueError("noncollinear landmark geometry required")
    return names,x,y


def _fit(x,y):
    xc,yc=x-x.mean(axis=0),y-y.mean(axis=0)
    u,_,vt=np.linalg.svd(xc.T@yc)
    correction=np.eye(3)
    correction[2,2]=np.sign(np.linalg.det(vt.T@u.T))
    q=vt.T@correction@u.T
    a=np.eye(4)
    a[:3,:3]=q
    a[:3,3]=y.mean(axis=0)-q@x.mean(axis=0)
    return _rigid(a)


def _residuals(a,pairs):
    ids,x,y=pairs
    residual=np.linalg.norm(_apply(a,x)-y,axis=1)
    if not np.isfinite(residual).all():
        raise ValueError("nonfinite landmark error")
    return {"pairs":[{"id":k,"fixed_lps_mm":p.tolist(),"moving_lps_mm":q.tolist(),
                      "error_mm":float(e)} for k,p,q,e in zip(ids,x,y,residual)],
            "rms_mm":float(np.sqrt(np.mean(residual**2))),
            "max_mm":float(residual.max())}


def _check_inputs(fixed,moving,fixed_labels,moving_labels,label_ids):
    for image,labels in ((fixed,fixed_labels),(moving,moving_labels)):
        if (not isinstance(image,ImageVolume) or image.kind!="intensity"
                or not isinstance(labels,ImageVolume) or labels.kind!="label"
                or image.shape!=labels.shape or not image.spatial.same(labels.spatial)
                or image.data.size>MAX_VOXELS):
            raise ValueError("bounded aligned intensity and label volumes required for each phase")
    if (not isinstance(label_ids,dict) or not set(REQUIRED)<=set(label_ids)<=set(REQUIRED+OPTIONAL)
            or any(type(v) is not int or not 0<v<2**64 for v in label_ids.values())
            or len(set(label_ids.values()))!=len(label_ids)):
        raise ValueError("explicit distinct nonzero anatomy label IDs required")
    for labels in (fixed_labels,moving_labels):
        if any(int(v) not in {0,*label_ids.values()} for v in np.unique(labels.data)):
            raise ValueError("unmapped source label ID")
        maximum=1 if labels.data.dtype.kind=="b" else int(np.iinfo(labels.data.dtype).max)
        if any(v>maximum for v in label_ids.values()):
            raise ValueError("label ID exceeds native dtype")
        # The established normal-section contract requires a reviewed
        # nonempty TL. Whole-phase missing TL is not an occlusion diagnosis.
        if not np.any(labels.data==np.asarray(label_ids["true_lumen"],dtype=labels.data.dtype)):
            raise ValueError("reviewed nonempty true lumen required in both phases")


def _sample_support(source,target,a,label_ids):
    """Source center samples mapped to target; exact integer nearest lookup."""
    shape=source.shape
    total=math.prod(shape)
    source_flat=source.data.ravel(order="C")
    count=0
    metrics={k:[0,0,0,0] for k in label_ids}
    # Use the label volumes' own geometries, not an assumed common voxel grid.
    mapping=np.linalg.solve(target.spatial.affine,a@source.spatial.affine)
    if not np.isfinite(mapping).all():
        raise ValueError("nonfinite index transform")
    bound=np.asarray(target.shape)-1
    for start in range(0,total,CHUNK):
        end=min(total,start+CHUNK)
        xyz=np.column_stack(np.unravel_index(np.arange(start,end),shape))
        ijk=_apply(mapping,xyz)
        if not np.isfinite(ijk).all():
            raise ValueError("nonfinite resampling coordinates")
        valid=_inside(ijk,target.shape)
        count+=int(valid.sum())
        nearest=np.floor(np.clip(ijk[valid],0,bound)+.5).astype(np.intp)
        observed=source_flat[start:end]
        s=observed[valid]
        t=target.data[tuple(nearest.T)]
        for name,k in label_ids.items():
            own=np.asarray(k,dtype=source.data.dtype)
            other=np.asarray(k,dtype=target.data.dtype)
            mask=s==own
            counterpart=t==other
            m=metrics[name]
            m[0]+=int(np.count_nonzero(observed==own))
            m[1]+=int(mask.sum())
            m[2]+=int(counterpart.sum())
            m[3]+=int(np.count_nonzero(mask&counterpart))
    return {"source_voxels":total,"common_support_voxels":count,
            "common_support_fraction":count/total,
            "labels":{k:{"native_source_label_voxels":v[0],"supported_source_label_voxels":v[1],
                         "source_label_support_fraction":v[1]/v[0] if v[0] else None,
                         "source_label_voxels_on_common_support":v[1],
                         "mapped_target_label_voxels_on_common_support":v[2],
                         "intersection_voxels":v[3],
                         "dice_on_common_support":2*v[3]/(v[1]+v[2]) if v[1]+v[2] else None}
                      for k,v in metrics.items()}}


def _native_mask_volume(mask):
    n=int(mask.data.sum())
    clipped=any(np.take(mask.data,j,axis=i).any()
                for i in range(3) for j in (0,mask.shape[i]-1))
    volume=float(n*abs(np.linalg.det(mask.spatial.matrix)))
    if not math.isfinite(volume):
        raise ValueError("nonfinite native label volume")
    return {"observed_volume_mm3":volume,"voxel_count":n,
            "touches_image_boundary":bool(clipped),"label_present":bool(n)}


def _change(a,b):
    delta=b-a
    relative=delta/a if a>0 else None
    if not math.isfinite(delta) or (relative is not None and not math.isfinite(relative)):
        raise ValueError("nonfinite remodeling difference")
    return {"delta":delta,"relative_change_fraction":relative}


def _phase_masks(labels,label_ids,spatial=None):
    return {k:ImageVolume(labels.data==np.asarray(v,dtype=labels.data.dtype),
                         spatial or labels.spatial,"mask") for k,v in label_ids.items()}


def _measure(fixed_labels,moving_labels,label_ids,a,path,section,f_support,m_support):
    # Rigid coordinate re-expression only: native moving voxel bytes unchanged.
    # Both phases are sampled at exactly the same baseline physical planes.
    q,t=a[:3,:3],a[:3,3]
    m=moving_labels.spatial
    pulled=Spatial(q.T@(m.origin-t),m.spacing,q.T@m.direction)
    fixed_masks=_phase_masks(fixed_labels,label_ids)
    moving_masks=_phase_masks(moving_labels,label_ids,pulled)
    native={}
    for name in label_ids:
        # Volume is a native measurement, independent of the fitted rigid
        # matrix and its floating-point determinant. Use the original geometry
        # rather than the pulled-back section sampling geometry.
        moving_native=moving_masks[name].data
        x=_native_mask_volume(fixed_masks[name])
        y=_native_mask_volume(ImageVolume(moving_native,moving_labels.spatial,"mask"))
        status="ok"
        if not x["label_present"] or not y["label_present"]:
            status="label_absent_in_one_or_both_phases"
        elif x["touches_image_boundary"] or y["touches_image_boundary"]:
            status="native_label_touches_image_boundary"
        elif (f_support["labels"][name]["source_label_support_fraction"]!=1.
              or m_support["labels"][name]["source_label_support_fraction"]!=1.):
            status="native_label_not_fully_in_common_support"
        native[name]={"fixed":x,"moving":y,"status":status,"change_mm3":
                      _change(x["observed_volume_mm3"],y["observed_volume_mm3"]) if status=="ok" else None}
    pf=longitudinal_profile(fixed_masks,path,**section)
    pm=longitudinal_profile(moving_masks,path,**section)
    rows=[]
    for f,g in zip(pf["stations"],pm["stations"]):
        if f["arc_length_mm"]!=g["arc_length_mm"] or f["origin_lps_mm"]!=g["origin_lps_mm"]:
            raise ValueError("phase station correspondence mismatch")
        measurements={}
        for target in TARGETS:
            x,y=f["longitudinal"][target],g["longitudinal"][target]
            ok=x["status"]==y["status"]=="ok"
            measurements[target]={"fixed_status":x["status"],"moving_status":y["status"],
                "fixed_area_mm2":x["area_mm2"],"moving_area_mm2":y["area_mm2"],
                "area_change_mm2":_change(x["area_mm2"],y["area_mm2"]) if ok else None,
                "equivalent_diameter_change_mm":_change(x["equivalent_circle_diameter_mm"],
                    y["equivalent_circle_diameter_mm"]) if ok else None}
        rows.append({"index":f["index"],"arc_length_mm":f["arc_length_mm"],
                     "fixed_origin_lps_mm":f["origin_lps_mm"],
                     "moving_origin_lps_mm":_apply(a,f["origin_lps_mm"]).tolist(),
                     "fixed_flags":f["flags"],"moving_flags":g["flags"],"targets":measurements})
    summary={}
    for target in TARGETS:
        good=[row["targets"][target]["area_change_mm2"] is not None for row in rows]
        length=math.fsum(rows[i+1]["arc_length_mm"]-rows[i]["arc_length_mm"]
                         for i in range(len(rows)-1) if good[i] and good[i+1])
        summary[target]={"paired_eligible_stations":sum(good),"paired_covered_arc_length_mm":length,
                         "paired_covered_arc_fraction":min(1.,length/pf["total_arc_length_mm"])}
    return {"native_label_volumes":native,"stations":rows,"paired_section_summary":summary,
            "total_baseline_arc_length_mm":pf["total_arc_length_mm"],
            "section_parameters":section,
            "method":"same_fixed_physical_planes_on_native_phase_grids_no_label_resampling"}


def compare_phases(fixed,moving,fixed_labels,moving_labels,*,label_ids,path,section,registration):
    """Review-gated paired-phase rigid registration and remodeling report.

    Landmark and support gates reject quantitative comparison, not just add
    a warning. Dice is a descriptive overlap metric, never a registration
    acceptance criterion for anatomy that may truly have changed.
    """
    _check_inputs(fixed,moving,fixed_labels,moving_labels,label_ids)
    if (not isinstance(path,VesselPath) or len(path.points)>MAX_STATIONS
            or not isinstance(section,dict) or set(section)!={"half_width_mm","sample_step_mm","station_step_mm"}):
        raise ValueError("reviewed baseline path and explicit section sampling required")
    section={k:_positive(v,k) for k,v in section.items()}
    if not _inside(fixed.spatial.index(path.points),fixed.shape).all():
        raise ValueError("baseline centerline outside voxel-center support")
    if not isinstance(registration,dict):
        raise ValueError("explicit reviewed rigid registration required")
    required={"mode","validation_landmarks","max_validation_error_mm","min_common_support_fraction","reviewed"}
    mode=registration.get("mode")
    extra={"landmarks":{"fit_landmarks"},"supplied_rigid":{"fixed_to_moving_lps"},"intensity_rigid":{"iterations"}}
    if mode not in extra or set(registration)!=required|extra[mode] or registration["reviewed"] is not True:
        raise ValueError("explicit reviewed registration mode and gates required")
    max_error=_number(registration["max_validation_error_mm"],"landmark error gate")
    min_support=_number(registration["min_common_support_fraction"],"support gate")
    if max_error<=0 or not 0<min_support<=1:
        raise ValueError("positive error and (0,1] support gates required")
    validation=_pairs(registration["validation_landmarks"],fixed,moving)
    fit=None
    optimizer=None
    if mode=="landmarks":
        fit=_pairs(registration["fit_landmarks"],fixed,moving)
        if set(fit[0])&set(validation[0]) or any(
                np.any(np.linalg.norm(x[:,None]-y[None,:],axis=-1)<=1e-6)
                for x,y in zip(fit[1:],validation[1:])):
            raise ValueError("fit and independent validation landmark sets must be disjoint")
        a=_fit(fit[1],fit[2])
    elif mode=="supplied_rigid":
        a=_rigid(registration["fixed_to_moving_lps"])
    else:
        iterations=registration["iterations"]
        if type(iterations) is not int or not 1<=iterations<=500:
            raise ValueError("bounded rigid registration iteration count required")
        from .registration import register
        _,transform,optimizer=register(fixed,moving,mode="rigid",iterations=iterations)
        origin=np.asarray(transform.TransformPoint((0.,0.,0.)),float)
        a=np.eye(4); a[:3,3]=origin
        a[:3,:3]=np.column_stack([np.asarray(transform.TransformPoint(tuple(v)),float)-origin for v in np.eye(3)])
        a=_rigid(a)
    tre=_residuals(a,validation)
    # Inverse proper rigid mapping, without scaling or deformation.
    inv=np.eye(4); inv[:3,:3]=a[:3,:3].T; inv[:3,3]=-inv[:3,:3]@a[:3,3]
    f_support=_sample_support(fixed_labels,moving_labels,a,label_ids)
    m_support=_sample_support(moving_labels,fixed_labels,inv,label_ids)
    reasons=[]
    if tre["max_mm"]>max_error:
        reasons.append("validation_landmark_error")
    if min(f_support["common_support_fraction"],m_support["common_support_fraction"])<min_support:
        reasons.append("insufficient_common_support")
    report={"schema":"eonmedimage.paired-phase-remodeling","version":1,
            "coordinate_system":"LPS","units":"mm","clinical_validation":False,
            "label_ids":{k:str(v) for k,v in label_ids.items()},
            "source_sha256":{"fixed_image":fingerprint(fixed),"moving_image":fingerprint(moving),
                             "fixed_labels":fingerprint(fixed_labels),"moving_labels":fingerprint(moving_labels)},
            "native_geometry":{"fixed":fixed_labels.spatial.to_dict(),"moving":moving_labels.spatial.to_dict(),
                               "fixed_shape_xyz":list(fixed_labels.shape),"moving_shape_xyz":list(moving_labels.shape)},
            "registration":{"mode":mode,"fixed_to_moving_lps":a.tolist(),
                            "moving_to_fixed_lps":inv.tolist(),"fit_landmarks":_residuals(a,fit) if fit else None,
                            "validation_landmarks":tre,"optimizer":optimizer,
                            "max_validation_error_mm":max_error,"min_common_support_fraction":min_support,
                            "status":"REJECTED" if reasons else "RESEARCH_GATES_PASSED",
                            "rejection_reasons":reasons},
            "common_support":{"fixed_to_moving":f_support,"moving_to_fixed":m_support,
                              "method":"nearest_integer_label_on_native_source_voxel_centers"},
            "remodeling":None}
    if not reasons:
        report["remodeling"]=_measure(fixed_labels,moving_labels,label_ids,a,path,section,f_support,m_support)
    return report


def measure_spec(spec_path,output_path):
    spec_path=Path(spec_path).resolve()
    spec=_json(spec_path)
    keys={"fixed_image","moving_image","fixed_labels","moving_labels","label_ids","paths","path_index",
          "section","registration","coordinate_system","units","reviewed"}
    if (not isinstance(spec,dict) or set(spec)!=keys or spec["reviewed"] is not True
            or (spec["coordinate_system"],spec["units"])!=("LPS","mm")):
        raise ValueError("explicit reviewed paired-phase LPS/mm specification required")
    out=Path(output_path)
    if out.suffix.lower()!=".json" or out.exists() or out.is_symlink():
        raise ValueError("new paired-phase JSON report required")
    base=spec_path.parent
    doc=_json(base/spec["paths"])
    i=spec["path_index"]
    if ((doc.get("coordinate_system"),doc.get("units"))!=("LPS","mm")
            or type(i) is not int or not 0<=i<len(doc["paths"])):
        raise ValueError("explicit baseline LPS/mm path index required")
    points=doc["paths"][i]["points"]
    if len(points)>MAX_STATIONS:
        raise ValueError("baseline path exceeds station budget")
    volumes=[]
    for name,kind in (("fixed_image","intensity"),("moving_image","intensity"),
                      ("fixed_labels","label"),("moving_labels","label")):
        v=read_volume(base/spec[name],kind)
        if v.data.size>MAX_VOXELS:
            raise ValueError("crop source volumes to remodeling voxel budget")
        volumes.append(v)
    report=compare_phases(*volumes,label_ids=spec["label_ids"],path=VesselPath(points),
                         section=spec["section"],registration=spec["registration"])
    report["path_index"]=i
    text=json.dumps(report,indent=2,allow_nan=False)+"\n"
    with out.open("x",encoding="utf-8") as f:
        f.write(text)
    return report
