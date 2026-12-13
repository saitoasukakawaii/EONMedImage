"""Post-hoc TL/FL error attribution from existing original-grid evidence.

No inference, training, correction or test-driven model selection. All
counts use the complete original field, including distant false positives.
ROI metrics are descriptive and never replace whole-grid qualification.
"""
import json
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest
from ..io.volume import read_volume
from .contracts import fingerprint
from .dataset import load_manifest
from .evidence import check_evidence
from .localization import check_geometry

def confusion(reference,prediction,*,block_voxels=1_000_000):
    """Rows reference 0/TL/FL; columns prediction 0/TL/FL."""
    if reference.kind!="label" or prediction.kind!="label" or reference.shape!=prediction.shape or not reference.spatial.same(prediction.spatial):
        raise ValueError("aligned integer TL/FL grids required")
    if type(block_voxels)is not int or not 1<=block_voxels<=4_000_000:
        raise ValueError("bounded confusion block size required")
    return _matrix(reference.data,prediction.data,block_voxels)

def _matrix(a,b,budget):
    total=np.zeros(9,np.int64)
    # buffered C-order iteration bounds conversion memory even for a
    # non-contiguous crop, reflected axis or Fortran-ordered source.
    with np.nditer([a,b],flags=["external_loop","buffered","zerosize_ok"],
                   op_flags=[["readonly"],["readonly"]],order="C",buffersize=budget) as it:
        for x,y in it:
            if x.dtype.kind not in "bui" or y.dtype.kind not in "bui" or np.any(x<0) or np.any(y<0) or np.any(x>2) or np.any(y>2):
                raise ValueError("unknown TL/FL label")
            ix=x.astype(np.int64)*3+y.astype(np.int64)
            total+=np.bincount(ix,minlength=9)
    return total.reshape(3,3)

def _ratio(n,d):
    return float(n/d) if d else None

def _class_rows(m,inside=None):
    out={}
    for k in (1,2):
        other=3-k
        tp=int(m[k,k]); n=int(m[k,:].sum()); p=int(m[:,k].sum())
        fp=int(m[0,k]); swap_fp=int(m[other,k]); bg_fn=int(m[k,0]); swap_fn=int(m[k,other])
        row={"reference_voxels":n,"prediction_voxels":p,"tp":tp,
             "false_positive_background":fp,"false_positive_other_lumen":swap_fp,
             "false_negative_background":bg_fn,"false_negative_other_lumen":swap_fn,
             "dice":_ratio(2*tp,n+p),"precision":_ratio(tp,p),"recall":_ratio(tp,n),
             "volume_relative_error":_ratio(p-n,n)}
        if inside is not None:
            retained=int(inside[k,:].sum()); outside=n-retained
            if outside<0 or outside>bg_fn: raise ValueError("ROI confusion cannot account for all reference voxels")
            row.update({"reference_inside_roi":retained,"false_negative_outside_roi":outside,
                        "false_negative_background_inside_roi":bg_fn-outside,
                        "roi_coverage":_ratio(retained,n),
                        "dice_upper_bound_given_roi":_ratio(2*retained,n+retained),
                        "dice_inside_roi":_ratio(2*tp,retained+p)})
        out[str(k)]=row
    return out

def _union(m):
    tp=int(m[1:,1:].sum()); n=int(m[1:,:].sum()); p=int(m[:,1:].sum())
    return {"tp":tp,"fp":int(m[0,1:].sum()),"fn":int(m[1:,0].sum()),
            "dice":_ratio(2*tp,n+p),"within_lumen_class_swaps":int(m[1,2]+m[2,1])}

def _profile(reference,prediction,slab_mm,budget):
    """Physical LPS superior-inferior slabs for cardinal acquisitions.

    No assumption that native array axis 2 is anatomical superior. Oblique
    data retain global counts but explicitly abstain from this optional
    profile rather than mislabelling the anatomical direction.
    """
    d=reference.spatial.direction; axis=int(np.argmax(abs(d[2,:])))
    if not np.isclose(abs(d[2,axis]),1.,atol=1e-6,rtol=0):
        return {"state":"UNSUPPORTED_OBLIQUE","slabs":[]}
    n=reference.shape[axis]; step=float(reference.spatial.spacing[axis])
    centers=reference.spatial.origin[2]+d[2,axis]*step*np.arange(n)
    low=float(min(centers)-step/2)
    bin_ids=np.floor((centers-low)/slab_mm).astype(np.int64)
    slabs=[]
    for k in sorted(set(bin_ids.tolist())):
        ix=np.flatnonzero(bin_ids==k)
        sl=[slice(None)]*3; sl[axis]=slice(int(ix.min()),int(ix.max())+1)
        m=_matrix(reference.data[tuple(sl)],prediction.data[tuple(sl)],budget)
        slabs.append({"lps_z_start_mm":low+k*slab_mm,"lps_z_stop_mm":low+(k+1)*slab_mm,
                      "slice_count":len(ix),"confusion":m.tolist(),"classes":_class_rows(m),"union":_union(m)})
    return {"state":"SCORED","slabs":slabs,"scope":"scan-relative physical LPS z bins, not homologous anatomical segments"}

def attribute_errors(image,reference,prediction,*,geometry=None,slab_mm=None,block_voxels=1_000_000):
    if image.kind!="intensity" or image.shape!=reference.shape or not image.spatial.same(reference.spatial):
        raise ValueError("original intensity/reference grid mismatch")
    m=confusion(reference,prediction,block_voxels=block_voxels)
    if not all(int(m[k,:].sum()) for k in (1,2)): raise ValueError("both reference lumina required")
    inside=None; roi=None
    if geometry is not None:
        g=check_geometry(image,prediction,geometry)
        lo,hi=geometry["roi_start_xyz"],geometry["roi_stop_xyz"]
        sl=tuple(slice(a,b) for a,b in zip(lo,hi))
        inside=_matrix(reference.data[sl],prediction.data[sl],block_voxels)
        if np.any(inside>m) or not np.array_equal(inside[:,1:],m[:,1:]):
            raise ValueError("ROI confusion does not account for all predicted foreground")
        roi={**g,"confusion_inside_roi":inside.tolist()}
    result={"confusion":m.tolist(),"label_order":["background","true_lumen","false_lumen"],
            "classes":_class_rows(m,inside),"union":_union(m),"roi":roi,
            "voxel_volume_mm3":float(np.prod(image.spatial.spacing)),
            "scope":"post-hoc error counts; no ground-truth-derived inference or model selection"}
    if slab_mm is not None:
        if type(slab_mm) not in (int,float) or not np.isfinite(slab_mm) or slab_mm<=0:
            raise ValueError("positive physical slab width required")
        # Avoid unbounded profile output when a sub-voxel bin was requested.
        if slab_mm<min(image.spatial.spacing): raise ValueError("slab smaller than a source voxel")
        result["longitudinal"]=_profile(reference,prediction,float(slab_mm),block_voxels)
    return result

def diagnose_cohort(manifest,evidence_root,*,split="test",slab_mm=None,require_roi=False):
    """Recheck all expected frozen raw evidence. No inference or corrections.

    Keep missing, corrupt and nonqualified cases visible; never silently
    average only successful cases. Diagnostic completeness is separate
    from the original segmentation gate.
    """
    if split not in ("validation","test") or type(require_roi)is not bool:
        raise ValueError("explicit validation/test diagnostic split required")
    root=Path(evidence_root).absolute()
    if root.is_symlink() or not root.is_dir(): raise ValueError("unsafe evidence root")
    cases=[c for c in load_manifest(manifest) if c.split==split]
    if not cases: raise ValueError("no declared diagnostic cases")
    rows=[]; identity=None
    for c in cases:
        try:
            pack=root/c.id
            if not pack.is_dir() or pack.is_symlink(): raise ValueError("missing frozen evidence")
            if (pack/"review.json").exists() or (pack/"edit.json").exists():
                raise ValueError("reviewed/corrected output cannot qualify raw prediction")
            audit=check_evidence(pack)
            run=json.loads((pack/"run.json").read_text())
            config=json.loads((pack/"configuration.json").read_text()) if (pack/"configuration.json").exists() else None
            current={"model":run["model"],"device":run["device_requested"],"configuration":config,"policy":audit["policy"]}
            if run.get("parent_evidence_sha256") is not None or tuple(run["model"]["labels"])!=(1,2):
                raise ValueError("raw TL/FL evidence required")
            im,ref=c.load()
            if audit["input_sha256"]!=fingerprint(im) or audit["ground_truth_sha256"]!=fingerprint(ref):
                raise ValueError("evidence source/reference identity differs")
            pred=read_volume(pack/"prediction.npz","label")
            if audit["prediction_sha256"]!=fingerprint(pred): raise ValueError("prediction identity differs")
            aux=json.loads((pack/"auxiliary.json").read_text()) if (pack/"auxiliary.json").exists() else {}
            geo=aux.get("geometry")
            if require_roi and geo is None: raise ValueError("missing crop geometry")
            result=attribute_errors(im,ref,pred,geometry=geo,slab_mm=slab_mm)
            for k in ("1","2"):
                if result["classes"][k]["dice"]!=audit["metrics"][k]["dice"]:
                    raise ValueError("independent Dice counts differ")
            if identity is None: identity=current
            if current!=identity: raise ValueError("mixed evidence model/configuration")
            rows.append({"case":c.id,"group":c.group,"scored":True,"segmentation_gate_passed":audit["passed"],
                         "evidence_sha256":digest(pack/"manifest.json"),"diagnostics":result})
        except Exception as exc:
            rows.append({"case":c.id,"group":c.group,"scored":False,"error_type":type(exc).__name__,"reason":str(exc)})
    complete=all(r["scored"] for r in rows)
    summary=None
    if complete:
        grouped={}
        for row in rows: grouped.setdefault(row["group"],[]).append(row["diagnostics"])
        summary={"groups":len(grouped),
                 "group_mean_class_dice":{k:float(np.mean([np.mean([r["classes"][k]["dice"] for r in v]) for v in grouped.values()])) for k in ("1","2")},
                 "group_mean_union_dice":float(np.mean([np.mean([r["union"]["dice"] for r in v]) for v in grouped.values()])),
                 "pooled_confusion":np.sum([r["diagnostics"]["confusion"] for r in rows],axis=0,dtype=np.int64).tolist()}
    return {"schema":"eonmedimage.ai.error-diagnostics.v1","complete":complete,"split":split,
            "dataset_sha256":digest(manifest),"case_count":len(rows),"scored_cases":sum(r["scored"] for r in rows),
            "model_identity":identity,"all_segmentation_gates_passed":complete and all(r["segmentation_gate_passed"] for r in rows),
            "summary":summary,"cases":rows,
            "scope":"descriptive raw-evidence audit, not clinical qualification or test-based tuning"}


def diagnose_numeric_receipt(receipt):
    """Reconstruct precision/recall from a numeric-only fine-pilot receipt.

    No raw masks: cannot identify swaps, background FP specifically, or
    spatial error locations. Nonempty class counts and original Dice are
    required. Empty predicted classes are explicitly handled.
    """
    if not isinstance(receipt,dict) or receipt.get("state")!="EXECUTED" or not isinstance(receipt.get("cases"),list) or not receipt["cases"]:
        raise ValueError("executed fine-pilot numeric receipt required")
    rows=[]
    for i,row in enumerate(receipt["cases"],1):
        if "error_type" in row or "metrics" not in row or "coverage" not in row:
            rows.append({"case_index":i,"scored":False}); continue
        per={}
        for k in ("1","2"):
            m=row["metrics"][k]; c=row["coverage"][k]; d=m["dice"]; v=m["voxels"]
            if type(v)is not int or v<0 or d is None or not np.isfinite([d,c]).all() or not 0<=d<=1 or not 0<=c<=1:
                raise ValueError("invalid class numeric receipt")
            if v==0:
                if d!=0: raise ValueError("empty prediction has nonzero Dice")
                per[k]={"dice":0.,"precision":None,"recall":0.,"coverage":c,
                        "dice_upper_bound_given_roi":2*c/(1+c),"volume_ratio":0.,
                        "predicted_voxels":0,"reference_voxels":None,"tp":0,"fp":0,"fn":None}
                continue
            e=m.get("volume_relative_error")
            if e is None or not np.isfinite(e) or e<=-1: raise ValueError("volume ratio required for nonempty prediction")
            # Reverse the exact integer-count relation from the reported
            # metrics. Reject inconsistent or heavily rounded receipts.
            n=int(round(v/(1+e))); tp=int(round(d*(n+v)/2))
            if n<1 or not 0<=tp<=min(n,v) or not np.isclose((v-n)/n,e,rtol=0,atol=1e-10) or not np.isclose(2*tp/(n+v),d,rtol=0,atol=1e-10):
                raise ValueError("numeric receipt does not recover consistent voxel counts")
            retained=int(round(c*n))
            if not np.isclose(retained/n,c,rtol=0,atol=1e-10) or not tp<=retained<=n:
                raise ValueError("inconsistent ROI coverage")
            per[k]={"dice":d,"precision":tp/v,"recall":tp/n,"coverage":c,
                    "dice_upper_bound_given_roi":2*retained/(n+retained),
                    "volume_ratio":v/n,"predicted_voxels":v,"reference_voxels":n,
                    "tp":tp,"fp":v-tp,"fn":n-tp,"false_negative_outside_roi":n-retained,
                    "false_negative_inside_roi":retained-tp}
        rows.append({"case_index":i,"scored":True,"classes":per})
    return {"complete":all(r["scored"] for r in rows),"cases":rows,
            "scope":"numeric-only count reconstruction; no class-swap or spatial attribution possible"}
