"""Gap-aware longitudinal morphometry of reviewed dissection masks."""
import json
import math
from pathlib import Path

import numpy as np

from ..core.image import ImageVolume
from ..io.volume import read_volume
from .paths import VesselPath
from .cpr import stations
from .section_profile import section_profile, _positive, _json, MAX_STATIONS, REQUIRED, OPTIONAL

TARGETS = ("true_lumen", "false_lumen", "labelled_lumina")
MAX_VOXELS = 8_000_000


def _eligible(row, target):
    """Do not interpret a missing label, disconnected region or clipped ROI as stenosis."""
    if row["status"]!="ok":
        return None,row["status"]
    m = row["measurements"]["labels"]
    keys = ("true_lumen","false_lumen") if target=="labelled_lumina" else (target,)
    if any(m[k]["area_mm2"]<=0 for k in keys):
        return None,"target_not_sampled"
    if any(m[k]["components_4_connected"]!=1 for k in keys):
        return None,"multiple_target_components"
    return float(math.fsum(m[k]["area_mm2"] for k in keys)),"ok"


def _runs(values):
    """Closed ranges of consecutive eligible station indices."""
    indices = [i for i,v in enumerate(values) if v is not None]
    out = []
    for i in indices:
        if not out or i!=out[-1][-1]+1:
            out.append([i,i])
        else:
            out[-1][1]=i
    return out


def _interpolate(x0,x1,y0,y1,x):
    t = (x-x0)/(x1-x0)
    return (1-t)*y0+t*y1


def _integrals(s, values, start, end, *, require_full=False):
    """Integrate only eligible adjacent pairs; never bridge an invalid station."""
    length, areas = [], []
    for i in range(len(s)-1):
        lo,hi = max(start,s[i]),min(end,s[i+1])
        if hi<=lo:
            continue
        y0,y1 = values[i:i+2]
        if y0 is None or y1 is None:
            if require_full:
                raise ValueError("reference interval contains an ineligible station or gap")
            continue
        a = _interpolate(s[i],s[i+1],y0,y1,lo)
        b = _interpolate(s[i],s[i+1],y0,y1,hi)
        length.append(float(hi-lo))
        areas.append(float(hi-lo)*(.5*a+.5*b))
    covered = math.fsum(length)
    integral = math.fsum(areas)
    if not math.isfinite(covered) or not math.isfinite(integral):
        raise ValueError("nonfinite longitudinal integral")
    return covered,integral


def _finite_scalar(x, name):
    if (isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,float,np.integer,np.floating))
            or not math.isfinite(x)):
        raise ValueError("finite numeric "+name+" required")
    return float(x)


def _reference(s, values, config):
    if (not isinstance(config,dict) or set(config)!={"start_mm","end_mm","threshold_fraction","reviewed"}
            or config["reviewed"] is not True):
        raise ValueError("explicit reviewed reference interval and threshold required")
    start = _finite_scalar(config["start_mm"],"reference start")
    end = _finite_scalar(config["end_mm"],"reference end")
    threshold = _finite_scalar(config["threshold_fraction"],"area reduction threshold")
    if not 0<=start<end<=s[-1] or not 0<threshold<1:
        raise ValueError("reference interval must be within path and threshold in (0,1)")
    length,integral = _integrals(s,values,start,end,require_full=True)
    if not math.isclose(length,end-start,rel_tol=1e-12,abs_tol=0) or length<=0:
        raise ValueError("reference interval not fully covered")
    area = integral/length
    if not math.isfinite(area) or area<=0:
        raise ValueError("positive finite reference area required")
    return {"start_mm":start,"end_mm":end,"reference_area_mm2":area,
            "reference_equivalent_diameter_mm":2*math.sqrt(area/math.pi),
            "threshold_fraction":threshold,"reviewed":True,
            "method":"arc_weighted_piecewise_linear_mean"}


def _cross(s, reductions, i, j, threshold):
    a,b = reductions[i],reductions[j]
    if a==b:
        raise ValueError("threshold crossing not bracketed")
    t = (threshold-a)/(b-a)
    return float(s[i]+np.clip(t,0.,1.)*(s[j]-s[i]))


def _intervals(s, reductions, threshold):
    """Above-threshold observed runs with interpolated crossings only within valid runs."""
    out = []
    for left,right in _runs(reductions):
        i=left
        while i<=right:
            if reductions[i]<threshold:
                i+=1
                continue
            j=i
            while j<right and reductions[j+1]>=threshold:
                j+=1
            if i==left:
                start = float(s[i])
                start_kind = "path_endpoint" if i==0 else "invalid_gap"
            else:
                start = _cross(s,reductions,i-1,i,threshold)
                start_kind = "interpolated_threshold"
            if j==right:
                end = float(s[j])
                end_kind = "path_endpoint" if j==len(s)-1 else "invalid_gap"
            else:
                end = _cross(s,reductions,j,j+1,threshold)
                end_kind = "interpolated_threshold"
            peak = max(range(i,j+1),key=lambda k:reductions[k])
            out.append({"start_mm":start,"end_mm":end,"observed_length_mm":end-start,
                        "start_boundary":start_kind,"end_boundary":end_kind,
                        "length_censored":start_kind!="interpolated_threshold" or end_kind!="interpolated_threshold",
                        "first_station_index":i,"last_station_index":j,
                        "peak_station_index":peak,"peak_reduction_fraction":reductions[peak]})
            i=j+1
    return out


def longitudinal_profile(masks, path, *, half_width_mm, sample_step_mm, station_step_mm,
                         references=None):
    """Subdivide reviewed polyline, measure cross sections, summarize sampled lengths.

    All geometric measurements remain research-only. A target can be ineligible
    even when the underlying section has valid measurements. No branch selection,
    occlusion inference, automated normal reference or clinical severity is implied.
    """
    if not isinstance(masks,dict) or not set(REQUIRED)<=set(masks)<=set(REQUIRED+OPTIONAL):
        raise ValueError("explicit TL/FL masks and optional flap/thrombus required")
    if any(not isinstance(m,ImageVolume) or m.data.size>MAX_VOXELS for m in masks.values()):
        raise ValueError("crop longitudinal masks to voxel budget")
    step = _positive(station_step_mm,"station_step_mm")
    p,s,vertices = stations(path,step)
    if len(s)>MAX_STATIONS or not np.isfinite(s).all() or np.any(np.diff(s)<=0):
        raise ValueError("longitudinal station budget exceeded")
    references = {} if references is None else references
    if not isinstance(references,dict) or set(references)-set(TARGETS):
        raise ValueError("unknown reference target")
    profile = section_profile(masks,p,half_width_mm=half_width_mm,sample_step_mm=sample_step_mm)
    rows = profile["stations"]
    for i,row in enumerate(rows):
        if not math.isclose(row["arc_length_mm"],s[i],rel_tol=1e-12,abs_tol=1e-8):
            raise ValueError("subdivided path arc length inconsistent")
        row["arc_length_mm"] = float(s[i])
        row["source_vertex_index"] = int(vertices[i])
        row["longitudinal"] = {}
    summaries = {}
    total_length = float(s[-1])
    for target in TARGETS:
        eligibility = [_eligible(row,target) for row in rows]
        values = [v for v,_ in eligibility]
        runs = _runs(values)
        length,integral = _integrals(s,values,0.,total_length)
        valid = [i for i,v in enumerate(values) if v is not None]
        min_i = min(valid,key=lambda i:values[i]) if valid else None
        max_i = max(valid,key=lambda i:values[i]) if valid else None
        ref = _reference(s,values,references[target]) if target in references else None
        reductions = []
        for row,(area,status) in zip(rows,eligibility):
            ratio = area/ref["reference_area_mm2"] if ref is not None and area is not None else None
            if ratio is not None and not math.isfinite(ratio):
                raise ValueError("nonfinite reference area ratio")
            reduction = 1-ratio if ratio is not None else None
            reductions.append(reduction)
            row["longitudinal"][target] = {"status":status,"area_mm2":area,
                "equivalent_circle_diameter_mm":2*math.sqrt(area/math.pi) if area is not None else None,
                "area_reduction_fraction":reduction,
                "equivalent_diameter_reduction_fraction":1-math.sqrt(ratio) if ratio is not None else None}
        summaries[target] = {"eligible_stations":len(valid),"covered_arc_length_mm":length,
                "covered_arc_fraction":min(1.,length/total_length),
                "eligible_runs":[{"first_station_index":a,"last_station_index":b,
                                  "start_mm":float(s[a]),"end_mm":float(s[b])} for a,b in runs],
                "arc_weighted_mean_area_mm2":integral/length if length else None,
                "sampled_minimum":{"station_index":min_i,"arc_length_mm":float(s[min_i]),
                                  "area_mm2":values[min_i]} if min_i is not None else None,
                "sampled_maximum":{"station_index":max_i,"arc_length_mm":float(s[max_i]),
                                  "area_mm2":values[max_i]} if max_i is not None else None,
                "reference":ref,
                "area_reduction_candidates":_intervals(s,reductions,ref["threshold_fraction"]) if ref else None}
    profile.update(schema="eonmedimage.dissection-longitudinal-profile",version=1,
                   section_method=profile["method"],method="subdivided_centerline_gap_aware_analysis",
                   station_step_mm=step,total_arc_length_mm=total_length,
                   actual_max_station_spacing_mm=float(np.max(np.diff(s))),
                   source_vertex_count=len(path.points),summaries=summaries,
                   clinical_validation=False)
    return profile


def measure_spec(spec_path, output_path):
    """Local reviewed JSON request; never overwrite an existing report."""
    spec_path = Path(spec_path).resolve()
    spec = _json(spec_path)
    required = {"masks","paths","path_index","half_width_mm","sample_step_mm","station_step_mm","reviewed"}
    if (not isinstance(spec,dict) or not required<=set(spec)<=required|{"references"}
            or spec["reviewed"] is not True):
        raise ValueError("explicit reviewed longitudinal profile specification required")
    out = Path(output_path)
    if out.suffix.lower()!=".json" or out.exists() or out.is_symlink():
        raise ValueError("new longitudinal JSON output required")
    base = spec_path.parent
    paths = _json(base/spec["paths"])
    idx = spec["path_index"]
    if ((paths.get("coordinate_system"),paths.get("units"))!=("LPS","mm")
            or type(idx) is not int or not 0<=idx<len(paths["paths"])):
        raise ValueError("explicit reviewed LPS/mm path index required")
    points = paths["paths"][idx]["points"]
    if len(points)>MAX_STATIONS:
        raise ValueError("source path exceeds station budget")
    if (not isinstance(spec["masks"],dict)
            or not set(REQUIRED)<=set(spec["masks"])<=set(REQUIRED+OPTIONAL)):
        raise ValueError("explicit TL/FL mask specification required")
    masks = {}
    for name,file in spec["masks"].items():
        m = read_volume(base/file,"mask")
        if m.data.size>MAX_VOXELS:
            raise ValueError("crop longitudinal mask to voxel budget")
        masks[name]=m
    report = longitudinal_profile(masks,VesselPath(points),half_width_mm=spec["half_width_mm"],
                    sample_step_mm=spec["sample_step_mm"],station_step_mm=spec["station_step_mm"],
                    references=spec.get("references"))
    report["path_index"]=idx
    text=json.dumps(report,indent=2,allow_nan=False)+"\n"
    with out.open("x",encoding="utf-8") as f:
        f.write(text)
    return report
