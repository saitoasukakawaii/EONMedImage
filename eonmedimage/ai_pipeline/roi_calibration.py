"""Prespecified validation-only ROI selection with reusable raw predictions."""
import json,os,tempfile
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from ..io.volume import write_volume,read_volume
from .contracts import aligned,fingerprint
from .dataset import load_manifest
from .cascade import coarse_image
from .localization import roi_bounds,coverage

def candidates(base,options):
    if not isinstance(options,list) or not options or len(options)>32:
        raise ValueError("one to 32 prespecified ROI candidates required")
    result=[]
    for row in options:
        if not isinstance(row,dict) or set(row)-{"margin_mm","component_policy"}:
            raise ValueError("candidate may vary only margin and component selection")
        policy={**base,**row}
        # Candidates cannot alter resolution, max volume or the acceptance gate.
        if not np.isfinite(policy["margin_mm"]) or policy["margin_mm"]<0:
            raise ValueError("invalid margin")
        cp=policy.get("component_policy")
        if cp is not None:
            if not isinstance(cp,dict) or set(cp)!={"min_volume_mm3","max_components"} or type(cp["min_volume_mm3"]) not in (int,float) or not np.isfinite(cp["min_volume_mm3"]) or cp["min_volume_mm3"]<0 or type(cp["max_components"]) is not int or cp["max_components"]<1:
                raise ValueError("invalid candidate component policy")
        if policy in result: raise ValueError("duplicate ROI candidate")
        result.append(policy)
    return result

def _case_predictions(manifest,root,policies,coarse_predict,asset,reuse,min_coverage):
    val=[c for c in load_manifest(manifest,verify=False) if c.split=="validation"]
    if not val: raise ValueError("validation-only ROI calibration requires cases")
    contract={"schema":"eonmedimage.ai.roi-calibration.v1","dataset_sha256":digest(manifest),
              "coarse_asset_sha256":asset,"policies":policies,"min_coverage":min_coverage}
    if root.is_symlink(): raise ValueError("unsafe calibration directory")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("ROI calibration contract changed")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    for case in val:
        image,ref=case.load()
        low=coarse_image(image,policies[0]["coarse_spacing_mm"],policies[0]["max_voxels"])
        pack=root/case.id
        if pack.exists():
            if not reuse or pack.is_symlink() or any(p.is_symlink() for p in pack.iterdir()):
                raise ValueError("unsafe or unexpected validation cache")
            r=json.loads((pack/"receipt.json").read_text())
            if r["image_sha256"]!=fingerprint(low) or r["reference_sha256"]!=fingerprint(ref) or r["prediction_file_sha256"]!=digest(pack/"prediction.npz") or r["coarse_asset_sha256"]!=asset:
                raise ValueError("validation prediction cache changed")
            pred=aligned(low,read_volume(pack/"prediction.npz","label"))
            if r["prediction_sha256"]!=fingerprint(pred): raise ValueError("prediction identity changed")
        else:
            pred=aligned(low,coarse_predict(low))
            with tempfile.TemporaryDirectory(prefix=".roi-",dir=root) as tmp:
                stage=Path(tmp)/"case"; stage.mkdir()
                write_volume(pred,stage/"prediction.npz")
                dump_json(stage/"receipt.json",{"image_sha256":fingerprint(low),"reference_sha256":fingerprint(ref),
                    "prediction_sha256":fingerprint(pred),"prediction_file_sha256":digest(stage/"prediction.npz"),
                    "coarse_asset_sha256":asset})
                if pack.exists(): raise FileExistsError(pack)
                os.rename(stage,pack)
        if not set(map(int,np.unique(pred.data)))<={0,1}:
            raise ValueError("coarse calibration expects binary union labels")
        yield case,image,ref,low,pred

def calibrate_roi(manifest,directory,base,options,coarse_predict,*,coarse_asset_sha256,min_coverage,reuse=False):
    """Infer ONCE per validation image, score all frozen candidates.

    Choose the smallest mean ROI fraction among policies that cover every
    declared foreground class in EVERY validation case. No test labels
    or test images are opened. If none pass, block subsequent training.
    """
    if not isinstance(coarse_asset_sha256,str) or len(coarse_asset_sha256)!=64 or any(ch not in "0123456789abcdef" for ch in coarse_asset_sha256) or not np.isfinite(min_coverage) or not 0<min_coverage<=1:
        raise ValueError("frozen model and positive coverage required")
    root=Path(directory).absolute()
    policies=candidates(base,options)
    rows=[[] for p in policies]
    for case,im,ref,low,pred in _case_predictions(manifest,root,policies,coarse_predict,coarse_asset_sha256,reuse,min_coverage):
        for i,policy in enumerate(policies):
            try:
                lo,hi,diagnostic=roi_bounds(im,low,pred,roi_labels=[1],margin_mm=policy["margin_mm"],
                    max_voxels=policy["max_voxels"],max_roi_fraction=policy.get("max_roi_fraction",1.),
                    component_policy=policy.get("component_policy"))
                values=coverage(ref,lo,hi)
                rows[i].append({"case":case.id,"passed":min(values.values())>=min_coverage,
                    "coverage":values,"roi_fraction":diagnostic["roi_fraction"],
                    "bounds":[lo.tolist(),hi.tolist()],"selection":diagnostic["selection"]})
            except ValueError as exc:
                rows[i].append({"case":case.id,"passed":False,"reason":str(exc)})
    scores=[]; eligible=[]
    for i,row in enumerate(rows):
        passed=bool(row) and all(r["passed"] for r in row)
        mean=float(np.mean([r["roi_fraction"] for r in row])) if passed else None
        scores.append({"index":i,"policy":policies[i],"passed":passed,"mean_roi_fraction":mean,"cases":row})
        if passed: eligible.append((mean,i))
    index=min(eligible)[1] if eligible else None
    receipt={"schema":"eonmedimage.ai.roi-selection.v1","contract_sha256":digest(root/"contract.json"),
             "min_coverage":min_coverage,"coarse_asset_sha256":coarse_asset_sha256,
             "selected_index":index,"selected_policy":policies[index] if index is not None else None,
             "candidates":scores,"passed":index is not None,
             "scope":"validation-only engineering localization selection; no held-out accuracy claim"}
    # Recompute and compare a prior receipt; never tune a candidate based on test.
    path=root/"selection.json"
    if path.exists():
        if not reuse or json.loads(path.read_text())!=receipt: raise ValueError("ROI selection receipt differs")
    else: dump_json(path,receipt)
    return receipt


def reuse_validation_predictor(directory,coarse_asset_sha256,fallback):
    """Reuse the already checked validation prediction in fine-data creation."""
    root=Path(directory); index={}
    contract=json.loads((root/"contract.json").read_text())
    if contract["coarse_asset_sha256"]!=coarse_asset_sha256: raise ValueError("cache model mismatch")
    for pack in sorted(p for p in root.iterdir() if p.is_dir()):
        if pack.is_symlink() or any(p.is_symlink() for p in pack.iterdir()): raise ValueError("unsafe validation cache")
        row=json.loads((pack/"receipt.json").read_text())
        if row["coarse_asset_sha256"]!=coarse_asset_sha256 or row["image_sha256"] in index:
            raise ValueError("ambiguous validation prediction identity")
        index[row["image_sha256"]]=(pack,row)
    def predict(low):
        entry=index.get(fingerprint(low))
        if entry is None: return fallback(low)
        pack,row=entry
        if digest(pack/"prediction.npz")!=row["prediction_file_sha256"]: raise ValueError("validation prediction cache changed")
        pred=aligned(low,read_volume(pack/"prediction.npz","label"))
        if fingerprint(pred)!=row["prediction_sha256"]: raise ValueError("validation prediction identity changed")
        return pred
    return predict
