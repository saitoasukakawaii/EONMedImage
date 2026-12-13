"""Statistical ROI baseline without training or storing a neural localizer.

Training patients determine the canonical normalized median box. A fixed
candidate margin list is checked against development groups only. The
smallest passing margin is frozen, and no test image or label is opened.
This is localization, never a segmentation or clinical qualification.
"""
import json,os,tempfile
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from .contracts import numeric_image_fingerprint
from .dataset import load_manifest
from .global_localizer import canonical_box,reference_box,physical_bounds
from .localization import coverage

SCHEMA="eonmedimage.ai.median-box.v1"

def _code():
    root=Path(__file__).parent
    return {name:digest(root/name) for name in ("median_locator.py","global_localizer.py","localization.py","contracts.py","dataset.py")}

def _policy(p):
    if not isinstance(p,dict) or set(p)!={"margins_mm","min_coverage","max_roi_fraction"}:
        raise ValueError("explicit median ROI policy required")
    m=p["margins_mm"]
    if not isinstance(m,list) or not 1<=len(m)<=32 or any(type(x) not in (float,int) for x in m) or not np.isfinite(m).all() or min(m)<0 or len(set(m))!=len(m):
        raise ValueError("distinct nonnegative physical margin candidates required")
    if not np.isfinite([p["min_coverage"],p["max_roi_fraction"]]).all() or not 0<p["min_coverage"]<=1 or not 0<p["max_roi_fraction"]<=1:
        raise ValueError("invalid frozen coverage and size gates")

def _fit(manifest,policy):
    cases=load_manifest(manifest,verify=False)
    if not all(any(c.split==s for c in cases) for s in ("train","validation","test")):
        raise ValueError("train, validation and independent test groups required")
    train=[c for c in cases if c.split=="train"]
    dev=[c for c in cases if c.split!="test"]
    boxes=[]
    for c in train:
        im,ref=c.load()
        boxes.append(canonical_box(ref,reference_box(ref)).astype(np.float32))
        del im,ref
    prior=np.median(np.stack(boxes),axis=0).astype(np.float32).tolist()
    margins=sorted(policy["margins_mm"]); rows=[[] for _ in margins]
    seen=set()
    for c in dev:
        im,ref=c.load()
        key=numeric_image_fingerprint(im)
        if key in seen: raise ValueError("duplicate development image")
        seen.add(key)
        native=canonical_box(im,prior,inverse=True)
        for j,margin in enumerate(margins):
            lo,hi,fraction,size_ok=physical_bounds(im,native,margin_mm=margin,max_roi_fraction=policy["max_roi_fraction"])
            cov=coverage(ref,lo,hi)
            rows[j].append({"case":c.id,"split":c.split,"coverage":cov,"roi_fraction":fraction,
                            "passed":bool(size_ok and min(cov.values())>=policy["min_coverage"])})
        del im,ref
    out=[]
    for margin,items in zip(margins,rows):
        out.append({"margin_mm":margin,"passed":bool(items) and all(x["passed"] for x in items),
                    "mean_roi_fraction":float(np.mean([x["roi_fraction"] for x in items])),"cases":items})
    eligible=[r for r in out if r["passed"]]
    choice=min(eligible,key=lambda x:(x["mean_roi_fraction"],x["margin_mm"]))["margin_mm"] if eligible else None
    return {"prior_box":prior,"train_groups":sorted({c.group for c in train}),
            "validation_groups":sorted({c.group for c in dev if c.split=="validation"}),
            "development_selection":{"selected_margin_mm":choice,"passed":choice is not None,"candidates":out},
            "scope":"training median; margins checked on train and validation only"}

def prepare_median_locator(manifest,policy,destination,*,reuse=False):
    _policy(policy)
    root=Path(destination).absolute()
    contract={"schema":SCHEMA,"dataset_sha256":digest(manifest),"policy":policy,"code":_code()}
    if root.is_symlink(): raise ValueError("unsafe median locator root")
    if root.exists():
        if not reuse: raise FileExistsError(root)
        _,_,r,_,_=check_median_locator(manifest,root,require_pass=False)
        if json.loads((root/"contract.json").read_text())!=contract: raise ValueError("median locator policy changed")
        return r
    root.parent.mkdir(parents=True,exist_ok=True)
    result=_fit(manifest,policy)
    with tempfile.TemporaryDirectory(prefix=".median-roi-",dir=root.parent) as d:
        stage=Path(d)/"prior"; stage.mkdir()
        dump_json(stage/"contract.json",contract)
        dump_json(stage/"prior.json",{"schema":"eonmedimage.ai.statistical-box.v1","canonical_lps_box":result["prior_box"]})
        receipt={**result,"state":"FITTED_STATISTICAL_PRIOR","contract_sha256":digest(stage/"contract.json"),
                 "prior_sha256":digest(stage/"prior.json"),"no_neural_weights":True}
        dump_json(stage/"training.json",receipt)
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    return receipt

def check_median_locator(manifest,directory,*,require_pass=True):
    """Recompute the median and all candidate gates; do not run CNN inference."""
    root=Path(directory).absolute()
    if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("unsafe median locator")
    c=json.loads((root/"contract.json").read_text()); r=json.loads((root/"training.json").read_text())
    if c.get("schema")!=SCHEMA or c["dataset_sha256"]!=digest(manifest) or c["code"]!=_code():
        raise ValueError("median locator identity differs")
    _policy(c["policy"])
    actual=_fit(manifest,c["policy"])
    prior=json.loads((root/"prior.json").read_text())
    if prior!={"schema":"eonmedimage.ai.statistical-box.v1","canonical_lps_box":actual["prior_box"]}:
        raise ValueError("median prior differs from training data")
    expected={**actual,"state":"FITTED_STATISTICAL_PRIOR","contract_sha256":digest(root/"contract.json"),
              "prior_sha256":digest(root/"prior.json"),"no_neural_weights":True}
    if r!=expected: raise ValueError("median locator receipt differs")
    choice=actual["development_selection"]
    if require_pass and not choice["passed"]: raise ValueError("no development-qualified median ROI strategy")
    # Existing box-cascade evidence uses model_sha256 for the localization
    # asset identity. Here it identifies the statistical prior JSON, not
    # a trained neural model. Distinguish it explicitly in the contract.
    identity={"contract_sha256":digest(root/"contract.json"),"training_receipt_sha256":digest(root/"training.json"),
              "validation_boxes_sha256":None,"model_sha256":r["prior_sha256"],"asset_kind":"statistical_prior",
              "strategy":"median","margin_mm":choice["selected_margin_mm"]}
    return root,c,r,identity,{}
