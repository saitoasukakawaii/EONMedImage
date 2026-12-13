"""Physical thin-structure ROI planning and independent tear instance scoring.

No reference masks are accepted by the ROI planner. Instance evaluation
requires independently declared exhaustive tear reference annotation.
Connected mask components are a voxel proxy, not proven anatomical tears.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from ..core.image import ImageVolume
from ..preprocessing import crop
from .cascade import _grid
from .contracts import fingerprint


def _mask(mask, max_voxels):
    if (not isinstance(mask, ImageVolume) or mask.kind != "mask"
            or type(max_voxels) is not int or max_voxels < 1
            or math.prod(mask.shape) > max_voxels):
        raise ValueError("binary mask within explicit voxel budget required")
    return mask.data.astype(bool, copy=False)


def _components(mask, max_instances):
    ids, n = ndi.label(mask, ndi.generate_binary_structure(3, 1))
    if type(max_instances) is not int or not 1 <= max_instances <= 512 or n > max_instances:
        raise ValueError("component count exceeds explicit instance budget")
    return ids, n


def plan_detail_rois(candidate, *, margin_mm, max_voxels, max_instances,
                     max_roi_voxels, max_total_roi_voxels):
    """One explicit native bounding box per candidate component.

    No pruning of small candidates, no forced anatomical interpretation,
    no unrecorded clipping. Overlapping boxes remain separate.
    """
    mask = _mask(candidate, max_voxels)
    if (type(margin_mm) not in (int, float) or not math.isfinite(margin_mm) or margin_mm < 0
            or any(type(v) is not int or v < 1 for v in (max_roi_voxels, max_total_roi_voxels))):
        raise ValueError("explicit physical margin and positive ROI budgets required")
    ids, n = _components(mask, max_instances)
    margin = np.ceil(margin_mm/candidate.spatial.spacing)
    if not np.isfinite(margin).all():
        raise ValueError("physical margin exceeds numeric limits")
    shape = np.asarray(candidate.shape)
    rows, total = [], 0
    for i, box in enumerate(ndi.find_objects(ids), 1):
        lo = np.asarray([s.start for s in box], float)-margin
        hi = np.asarray([s.stop for s in box], float)+margin
        start = np.maximum(lo, 0).astype(int)
        stop = np.minimum(hi, shape).astype(int)
        count = math.prod(int(b-a) for a,b in zip(start, stop))
        total += count
        if count > max_roi_voxels or total > max_total_roi_voxels:
            raise ValueError("detail ROI budget exceeded; do not discard a candidate silently")
        rows.append({"component": i, "start_xyz": start.tolist(), "stop_xyz": stop.tolist(),
                     "native_voxels": count,
                     "margin_clipped_at_source_faces": [[j, side] for j in range(3)
                          for side, hit in ((0, lo[j] < 0), (-1, hi[j] > shape[j])) if hit]})
    return {"candidate_sha256": fingerprint(candidate), "component_count": n,
            "total_roi_voxels": total, "regions": rows,
            "scope": "unreviewed candidate-derived native ROI plan; overlapping boxes counted separately"}


def detail_input(image, candidate, region, *, margin_mm, max_voxels, max_instances,
                 max_roi_voxels, max_total_roi_voxels, spacing_mm):
    """Extract a specific reproducibly planned high-resolution input."""
    if (image.kind != "intensity" or image.shape != candidate.shape
            or not image.spatial.same(candidate.spatial)):
        raise ValueError("source image and candidate must share native grid")
    plan = plan_detail_rois(candidate, margin_mm=margin_mm, max_voxels=max_voxels,
                           max_instances=max_instances, max_roi_voxels=max_roi_voxels,
                           max_total_roi_voxels=max_total_roi_voxels)
    if type(region) is not int or not 1 <= region <= len(plan["regions"]):
        raise ValueError("explicit planned component index required")
    row = plan["regions"][region-1]
    native = crop(image, row["start_xyz"], row["stop_xyz"])
    fine = native if spacing_mm is None else _grid(native, spacing_mm, max_roi_voxels)
    return fine, {"candidate_sha256": plan["candidate_sha256"],
                  "source_sha256": fingerprint(image), "region": row,
                  "fine_sha256": fingerprint(fine), "fine_spatial": fine.spatial.to_dict(),
                  "fine_shape_xyz": list(fine.shape),
                  "scope": "local intensity input only; not a segmentation or anatomy approval"}


def score_instances(prediction, reference, *, reference_exhaustive, min_iou,
                    max_centroid_distance_mm, max_voxels, max_instances):
    a, b = _mask(prediction, max_voxels), _mask(reference, max_voxels)
    if (reference_exhaustive is not True or prediction.shape != reference.shape
            or not prediction.spatial.same(reference.spatial)
            or type(min_iou) not in (int,float) or not 0 < min_iou <= 1
            or type(max_centroid_distance_mm) not in (int,float)
            or not math.isfinite(max_centroid_distance_mm) or max_centroid_distance_mm <= 0):
        raise ValueError("exhaustive reference, aligned masks and explicit positive matching gates required")
    p, npred = _components(a, max_instances)
    r, nref = _components(b, max_instances)
    pc = np.bincount(p.ravel(), minlength=npred+1)[1:]
    rc = np.bincount(r.ravel(), minlength=nref+1)[1:]
    overlap = (a & b)
    pair = r[overlap].astype(np.int64)*(npred+1)+p[overlap]
    inter = np.bincount(pair, minlength=(nref+1)*(npred+1)).reshape(nref+1,npred+1)[1:,1:]
    def centers(mask, ids, n):
        if not n:
            return np.empty((0,3), float)
        return reference.spatial.world(np.asarray(ndi.center_of_mass(mask, ids, range(1,n+1))))
    rp, pp = centers(b,r,nref), centers(a,p,npred)
    iou = inter/(rc[:,None]+pc[None,:]-inter)
    distance = np.linalg.norm(rp[:,None,:]-pp[None,:,:], axis=2)
    eligible = (iou >= min_iou)&(distance <= max_centroid_distance_mm)
    matches = []
    if nref and npred:
        # Cardinality takes precedence over sum IoU; ineligible edges
        # are discarded after assignment, not counted as matches.
        weight = np.where(eligible, max(nref,npred)+1+iou, 0.)
        rr, cc = linear_sum_assignment(-weight)
        for i,j in zip(rr,cc):
            if eligible[i,j]:
                matches.append({"reference": int(i)+1, "prediction": int(j)+1,
                                "iou": float(iou[i,j]), "centroid_distance_mm": float(distance[i,j])})
    tp = len(matches)
    voxel = float(np.prod(reference.spatial.spacing))
    def records(count, points):
        return [{"id": i+1, "voxels": int(v), "volume_mm3": float(v*voxel),
                 "centroid_lps_mm": points[i].tolist()} for i,v in enumerate(count)]
    return {"prediction_sha256": fingerprint(prediction), "reference_sha256": fingerprint(reference),
            "reference_instances": records(rc,rp), "predicted_instances": records(pc,pp),
            "matches": matches, "true_positive": tp, "false_positive": npred-tp,
            "false_negative": nref-tp,
            "precision": tp/npred if npred else None, "recall": tp/nref if nref else None,
            "f1": 2*tp/(npred+nref) if npred+nref else None,
            "reference_components_with_split_overlap": [i+1 for i,v in enumerate((inter>0).sum(1)) if v>1],
            "prediction_components_with_merge_overlap": [i+1 for i,v in enumerate((inter>0).sum(0)) if v>1],
            "policy": {"min_iou": min_iou, "max_centroid_distance_mm": max_centroid_distance_mm},
            "scope": "voxel-component instance comparison; confirmed exhaustive reference declared by operator, not clinical validation"}
