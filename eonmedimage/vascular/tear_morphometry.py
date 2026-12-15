"""Explicit reviewed tear geometry, not automatic CTA tear detection."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import label, generate_binary_structure, binary_dilation

from ..core.image import ImageVolume
from ..io.volume import read_volume
from .paths import VesselPath
from .contours import _validate_polygon, signed_area

MAX_VOXELS = 8_000_000
MAX_TOTAL_VOXELS = 40_000_000
MAX_TEARS = 32
MAX_VERTICES = 256
MAX_PATH_POINTS = 4096
CONNECTIVITY = generate_binary_structure(3, 1)


def _contact(a, b, spatial):
    """Face-exact physical interface, oriented from mask a to mask b."""
    matrix = spatial.matrix
    total = 0.
    weighted = np.zeros(3)
    vector = np.zeros(3)
    patches = []
    for axis in range(3):
        lo, hi = [slice(None)]*3, [slice(None)]*3
        lo[axis], hi[axis] = slice(None,-1), slice(1,None)
        lo, hi = tuple(lo), tuple(hi)
        cross = np.cross(matrix[:,(axis+1)%3],matrix[:,(axis+2)%3])
        area = float(np.linalg.norm(cross))
        normal = cross/area
        if normal @ matrix[:,axis] < 0:
            normal = -normal
        for sign, adjacent in ((1,a[lo]&b[hi]),(-1,b[lo]&a[hi])):
            count = int(np.count_nonzero(adjacent))
            if not count:
                continue
            center = np.array([np.mean(k) for k in np.nonzero(adjacent)])
            center[axis] += .5
            weight = area*count
            total += weight
            weighted += weight*center
            vector += weight*sign*normal
            patches.append((weight,sign*normal,count))
    if not total:
        return None
    center = weighted/total
    coherence = float(np.linalg.norm(vector)/total)
    return {"area_mm2":total,"face_count":sum(x[2] for x in patches),
            "centroid_lps_mm":spatial.world(center).tolist(),
            "oriented_area_vector_mm2":vector.tolist(),
            "normal_coherence":min(1.,coherence),
            "mean_normal_lps":(vector/np.linalg.norm(vector)).tolist() if coherence>1e-8 else None,
            "_center_index":center,"_patches":patches}


def _projection(point, path, direction):
    """Closest polyline station; do not silently choose one tied branch."""
    p = path.points
    d = np.diff(p,axis=0)
    length = np.linalg.norm(d,axis=1)
    arc = path.arc_length
    if not np.isfinite(arc).all() or np.any(length<=0):
        raise ValueError("invalid centerline arc length")
    tangent = d/length[:,None]
    along = np.clip(np.sum((point-p[:-1])*tangent,axis=1),0.,length)
    projected = p[:-1]+along[:,None]*tangent
    distance = np.linalg.norm(projected-point,axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("nonfinite centerline projection")
    best = float(distance.min())
    hits = np.flatnonzero(distance<=best+1e-6)
    positions = arc[hits]+along[hits]
    row = {"distance_to_centerline_mm":best,"arc_length_mm":None,
           "projected_lps_mm":None,"tangent_lps":None,
           "direction_angle_to_centerline_deg":None,"flags":[]}
    if np.ptp(positions)>1e-6:
        row["flags"].append("ambiguous_centerline_station")
        return row
    k = int(np.argmin(distance))
    s = float(arc[k]+along[k])
    row.update(arc_length_mm=s,projected_lps_mm=projected[k].tolist())
    if s<=1e-6 or arc[-1]-s<=1e-6:
        row["flags"].append("centerline_endpoint_projection")
    if np.any(np.linalg.norm(tangent[hits]-tangent[k],axis=1)>1e-6):
        row["flags"].append("ambiguous_centerline_tangent")
        return row
    row["tangent_lps"] = tangent[k].tolist()
    if direction is not None:
        row["direction_angle_to_centerline_deg"] = float(
            np.degrees(np.arccos(np.clip(direction@tangent[k],-1.,1.))))
    return row


def planar_contour(points, tolerance_mm, direction=None):
    """Area of a user-reviewed simple boundary projected to its best-fit plane.

    The tolerance is a user-specified maximum orthogonal vertex residual.
    This is not an automatic orifice segmentation or an effective flow area.
    """
    p = np.asarray(points)
    if (p.ndim!=2 or p.shape[1]!=3 or not 3<=len(p)<=MAX_VERTICES
            or p.dtype.kind not in "iuf" or not np.isfinite(p).all()):
        raise ValueError("bounded finite LPS polygon required")
    if (isinstance(tolerance_mm,(bool,np.bool_)) or
            not isinstance(tolerance_mm,(int,float,np.integer,np.floating))
            or not math.isfinite(tolerance_mm) or tolerance_mm<=0):
        raise ValueError("explicit positive planarity tolerance required")
    p = p.astype(float)
    origin = p.mean(axis=0)
    centered = p-origin
    if not np.isfinite(centered).all():
        raise ValueError("nonfinite contour geometry")
    _,singular,axes = np.linalg.svd(centered,full_matrices=False)
    if singular[1]<=max(1e-10,1e-10*singular[0]):
        raise ValueError("degenerate contour plane")
    normal = np.cross(axes[0],axes[1])
    residual = float(np.max(np.abs(centered@normal)))
    if residual>tolerance_mm:
        raise ValueError("contour exceeds reviewed planarity tolerance")
    uv = centered@axes[:2].T
    # Reject adjacent collinear backtracking; the existing polygon gate
    # checks repeated vertices, degeneracy and nonadjacent intersections.
    edges = np.roll(uv,-1,axis=0)-uv
    lens = np.linalg.norm(edges,axis=1)
    if np.any(lens<=1e-10):
        raise ValueError("degenerate projected contour edge")
    unit = edges/lens[:,None]
    if np.any(np.sum(unit*np.roll(unit,1,axis=0),axis=1)<-1+1e-10):
        raise ValueError("backtracking contour edge")
    uv = _validate_polygon(uv)
    area = signed_area(uv)
    q = np.roll(uv,-1,axis=0)
    cross = uv[:,0]*q[:,1]-uv[:,1]*q[:,0]
    centroid = origin + (np.sum((uv+q)*cross[:,None],axis=0)/(6*area))@axes[:2]
    perimeter = float(np.linalg.norm(q-uv,axis=1).sum())
    oriented = None
    if direction is not None:
        dot = float(normal@direction)
        if abs(dot)>1e-6:
            oriented = (normal if dot>0 else -normal).tolist()
    if normal[np.argmax(np.abs(normal))]<0:
        normal = -normal
    if not np.isfinite([area,perimeter,*centroid]).all() or area<=0:
        raise ValueError("nonfinite or degenerate contour metrics")
    return {"method":"reviewed_polygon_best_fit_plane","area_mm2":area,
            "equivalent_circle_diameter_mm":2*math.sqrt(area/math.pi),
            "projected_perimeter_mm":perimeter,"centroid_lps_mm":centroid.tolist(),
            "plane_normal_lps_unsigned":normal.tolist(),
            "normal_lps_oriented_tl_to_fl":oriented,
            "max_planarity_residual_mm":residual,"planarity_tolerance_mm":float(tolerance_mm),
            "vertices":len(p),"clinical_validation":False}


def measure_tears(tl, fl, tears, *, path=None, contours=None):
    """Measure reviewed, exclusive and face-connected tear volumes.

    The direction is a geometric TL-contact to FL-contact centroid chord,
    not velocity or flow direction. Contact areas are staircase surfaces,
    not a smooth orifice. A truncated tear returns no complete metrics.
    """
    if (not isinstance(tears,dict) or not 1<=len(tears)<=MAX_TEARS or
            any(not isinstance(k,str) or not k.strip() or len(k)>128 for k in tears)):
        raise ValueError("bounded named reviewed tears required")
    if path is not None and (not isinstance(path,VesselPath) or len(path.points)>MAX_PATH_POINTS):
        raise ValueError("bounded reviewed centerline required")
    contours = {} if contours is None else contours
    if not isinstance(contours,dict) or set(contours)-set(tears):
        raise ValueError("contours must explicitly name reviewed tears")
    if (not isinstance(tl,ImageVolume) or tl.data.size>MAX_VOXELS
            or tl.data.size*(2+len(tears))>MAX_TOTAL_VOXELS):
        raise ValueError("crop masks to the tear measurement budget")
    masks = [tl,fl,*tears.values()]
    if any(not isinstance(m,ImageVolume) or m.kind!="mask" or m.shape!=tl.shape
            or not m.spatial.same(tl.spatial) or not m.data.any() for m in masks):
        raise ValueError("aligned nonempty binary tear/lumen masks required")
    a,b = (m.data.astype(bool,copy=False) for m in (tl,fl))
    occupied = a|b
    if np.any(a&b):
        raise ValueError("true and false lumen overlap")
    separate = np.zeros(tl.shape,dtype=bool)
    for name,m in tears.items():
        region = m.data.astype(bool,copy=False)
        if np.any(occupied&region):
            raise ValueError("tear and lumen masks must be mutually exclusive")
        if np.any(binary_dilation(region,structure=CONNECTIVITY)&separate):
            raise ValueError("separately named tear masks must not touch")
        if label(region,CONNECTIVITY)[1]!=1:
            raise ValueError("each tear must be face-connected")
        occupied |= region
        separate |= region
    spatial = tl.spatial
    voxel = abs(float(np.linalg.det(spatial.matrix)))
    if not math.isfinite(voxel) or voxel<=0:
        raise ValueError("invalid physical voxel volume")
    rows = []
    for name,m in sorted(tears.items()):
        region = m.data.astype(bool,copy=False)
        left,right = _contact(a,region,spatial),_contact(region,b,spatial)
        if left is None or right is None:
            raise ValueError("each reviewed tear must face-contact both lumina")
        center = spatial.world(np.array([np.mean(k) for k in np.nonzero(region)]))
        chord = spatial.matrix@(right["_center_index"]-left["_center_index"])
        norm = float(np.linalg.norm(chord))
        direction = chord/norm if norm>1e-8 else None
        flags = []
        if direction is None:
            flags.append("ambiguous_contact_centroid_direction")
        if any(side["normal_coherence"]<.5 for side in (left,right)):
            flags.append("dispersed_contact_normals")
        boundary = any(np.take(region,i,axis=k).any()
                       for k in range(3) for i in (0,region.shape[k]-1))
        row = {"name":name,"status":"ok","flags":flags,
               "observed_centroid_lps_mm":center.tolist(),"measurements":None,
               "centerline":_projection(center,path,direction) if path is not None else None,
               "reviewed_planar_contour":None}
        rows.append(row)
        if boundary:
            row["status"] = "truncated_at_image_boundary"
            flags.append("complete_area_not_reported")
            if name in contours:
                flags.append("contour_not_evaluated_for_truncated_tear")
            continue
        for side in (left,right):
            patches = side.pop("_patches")
            side.pop("_center_index")
            side["signed_projected_area_mm2"] = (float(np.asarray(side["oriented_area_vector_mm2"])@direction)
                                                   if direction is not None else None)
            side["absolute_face_projection_sum_mm2"] = (
                float(math.fsum(w*abs(n@direction) for w,n,_ in patches))
                if direction is not None else None)
        row["measurements"] = {"volume_mm3":float(region.sum()*voxel),
                               "tl_contact":left,"fl_contact":right,
                               "contact_centroid_separation_mm":norm,
                               "geometric_tl_to_fl_direction_lps":direction.tolist() if direction is not None else None}
        if name in contours:
            c = contours[name]
            if not isinstance(c,dict) or set(c)!={"points_lps_mm","planarity_tolerance_mm","reviewed"} or c["reviewed"] is not True:
                raise ValueError("explicitly reviewed planar contour specification required")
            metric = planar_contour(c["points_lps_mm"],c["planarity_tolerance_mm"],direction)
            index = spatial.index(c["points_lps_mm"])
            if np.any(index<-.5) or np.any(index>np.asarray(tl.shape)-.5):
                raise ValueError("reviewed contour outside image support")
            row["reviewed_planar_contour"] = metric
    return {"schema":"eonmedimage.reviewed-tear-morphometry","version":1,
            "coordinate_system":"LPS","units":"mm","source_shape_xyz":list(tl.shape),
            "source_spatial":spatial.to_dict(),"review_required":True,
            "contact_method":"voxel_face_area_not_smooth_orifice",
            "direct_tl_fl_contact_elsewhere":bool(np.any(binary_dilation(a,structure=CONNECTIVITY)&b)),
            "clinical_validation":False,"tears":rows}


def _json(path):
    def pairs(items):
        out = dict(items)
        if len(out)!=len(items):
            raise ValueError("duplicate tear specification key")
        return out
    return json.loads(Path(path).read_text(encoding="utf-8"),object_pairs_hook=pairs)


def load_spec(spec_path):
    spec_path = Path(spec_path).resolve()
    spec = _json(spec_path)
    required = {"true_lumen","false_lumen","tears","coordinate_system","units","reviewed"}
    if (not isinstance(spec,dict) or not required<=set(spec)<=required|{"paths","path_index","contours"}
            or spec["reviewed"] is not True or (spec["coordinate_system"],spec["units"])!=("LPS","mm")
            or ("paths" in spec)!=("path_index" in spec)):
        raise ValueError("explicit reviewed LPS/mm tear specification required")
    if not isinstance(spec.get("contours", {}), dict):
        raise ValueError("contours must be a named object")
    names = spec["tears"]
    if not isinstance(names,dict) or not 1<=len(names)<=MAX_TEARS:
        raise ValueError("bounded tear mask specification required")
    base = spec_path.parent
    tl,fl = (read_volume(base/spec[k],"mask") for k in ("true_lumen","false_lumen"))
    if tl.data.size>MAX_VOXELS or tl.data.size*(2+len(names))>MAX_TOTAL_VOXELS:
        raise ValueError("crop masks to the tear measurement budget")
    path = None
    if "paths" in spec:
        doc = _json(base/spec["paths"])
        i = spec["path_index"]
        if ((doc.get("coordinate_system"),doc.get("units"))!=("LPS","mm")
                or type(i) is not int or not 0<=i<len(doc["paths"])):
            raise ValueError("explicit LPS/mm path index required")
        points = doc["paths"][i]["points"]
        if len(points)>MAX_PATH_POINTS:
            raise ValueError("centerline exceeds point budget")
        path = VesselPath(points)
    masks = {}
    for name,file in names.items():
        mask = read_volume(base/file,"mask")
        if mask.shape!=tl.shape or not mask.spatial.same(tl.spatial):
            raise ValueError("tear mask geometry mismatch")
        masks[name] = mask
    return spec, tl, fl, masks, path


def measure_spec(spec_path, output_path):
    out = Path(output_path)
    if out.suffix.lower()!=".json" or out.exists() or out.is_symlink():
        raise ValueError("new JSON report required")
    spec,tl,fl,masks,path = load_spec(spec_path)
    report = measure_tears(tl,fl,masks,path=path,contours=spec.get("contours"))
    report["path_index"] = spec.get("path_index")
    text = json.dumps(report,indent=2,allow_nan=False)+"\n"
    with out.open("x",encoding="utf-8") as f:
        f.write(text)
    return report
