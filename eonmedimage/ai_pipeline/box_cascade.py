"""Connect a frozen whole-field locator to actual fine TL/FL training.

Only development groups are cropped for supervision. The localizer is not
selected using test results. A box is never exported as an anatomical mask.
The original source grid is the only test scoring grid.
"""
import json,os
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume
from ..preprocessing import crop,resample_to
from .contracts import aligned,fingerprint,numeric_image_fingerprint,ModelSpec,resolve_device
from .dataset import load_manifest
from .global_localizer import (_code as locator_code,_spec as locator_policy,
    _select_margin,reference_box,canonical_box,physical_bounds,predict_localization)
from .cascade import _grid
from .cascade_study import _publish_dev,_freeze_config,_model_receipt,_predictor,_sha
from .patch_training import train_patches
from .localization import coverage,check_geometry
from .evidence import write_evidence,check_evidence
from .median_locator import SCHEMA as MEDIAN_SCHEMA,check_median_locator
from .checkpoint_selection import select_checkpoints,validate_policy as validate_selection_policy

def _code():
    root=Path(__file__).parent
    return {k:digest(root/k) for k in ("box_cascade.py","global_localizer.py","cascade.py",
            "cascade_study.py","localization.py","streaming.py","evidence.py","median_locator.py","patch_sampling.py","volume_cache.py","checkpoint_selection.py")}

def _spec(doc):
    required={"strategy","fine","fine_spacing_mm","min_development_coverage","min_test_dice",
              "max_roi_voxels","max_output_voxels","max_host_bytes"}
    if not isinstance(doc,dict) or not required<=set(doc) or set(doc)-required-{"cache_max_bytes","checkpoint_selection"} or doc["strategy"] not in ("median","learned"):
        raise ValueError("explicit frozen locator strategy and fine policy required")
    if "cache_max_bytes" in doc and (type(doc["cache_max_bytes"])is not int or doc["cache_max_bytes"]<1):
        raise ValueError("positive cache disk budget required")
    fine=doc["fine"]
    if set(fine)!={"model","policy"} or fine["model"].get("classes")!=3 or fine["policy"]["loss"].get("thin_ids"):
        raise ValueError("fine model must use explicit background/TL/FL classes")
    if "checkpoint_selection" in doc: validate_selection_policy(doc["checkpoint_selection"],fine["policy"]["epochs"])
    s=doc["fine_spacing_mm"]
    if s is not None and (not isinstance(s,list) or len(s)!=3 or not np.isfinite(s).all() or min(s)<=0):
        raise ValueError("positive physical fine spacing or native spacing required")
    if not np.isfinite([doc["min_development_coverage"],doc["min_test_dice"]]).all() or not 0<doc["min_development_coverage"]<=1 or not 0<=doc["min_test_dice"]<=1:
        raise ValueError("invalid prespecified coverage/Dice gates")
    for k in ("max_roi_voxels","max_output_voxels","max_host_bytes"):
        if type(doc[k])is not int or doc[k]<1: raise ValueError("explicit positive memory/voxel limits required")

def _check_localizer(manifest,directory,strategy):
    """Independently replay validation choice and training-only median prior.

    Do not open test images or labels here. Verify frozen data and model bytes,
    not a caller-supplied boolean claiming localization success.
    """
    root=Path(directory).absolute()
    if root.is_symlink() or (root/"TRAIN.lock").exists() or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("unsafe or active localizer")
    c=json.loads((root/"contract.json").read_text())
    if c.get("schema")==MEDIAN_SCHEMA:
        if strategy!="median": raise ValueError("statistical locator supports median strategy only")
        return check_median_locator(manifest,root)
    r=json.loads((root/"training.json").read_text())
    p=c["policy"]; locator_policy(p)
    if c["schema"]!="eonmedimage.ai.global-box.v1" or c["dataset_sha256"]!=digest(manifest) or c["code"]!=locator_code() or r["state"]!="DEVELOPMENT_TRAINED" or r["contract_sha256"]!=digest(root/"contract.json") or r["model_sha256"]!=digest(root/"model.pt") or r["validation_boxes_sha256"]!=digest(root/"validation-boxes.json"):
        raise ValueError("frozen localizer identity differs")
    if strategy not in ("median","learned"): raise ValueError("explicit locator strategy required")
    cases=load_manifest(manifest,verify=False)
    train=[a for a in cases if a.split=="train"]; val=[a for a in cases if a.split=="validation"]
    if not train or not val or not any(a.split=="test" for a in cases): raise ValueError("source split incomplete")
    boxes=[]; seen=set()
    for a in train:
        im,ref=a.load(); key=numeric_image_fingerprint(im)
        if key in seen: raise ValueError("duplicate development image")
        seen.add(key)
        boxes.append(canonical_box(ref,reference_box(ref)).astype(np.float32))
    prior=np.median(np.stack(boxes),axis=0).astype(np.float32).tolist()
    if prior!=r["prior_box"]: raise ValueError("training median prior differs")
    saved=json.loads((root/"validation-boxes.json").read_text())
    if saved["cases"]!=[a.id for a in val] or len(saved["boxes"])!=len(val):
        raise ValueError("validation box cache differs")
    by_image={}
    for a,b in zip(val,saved["boxes"]):
        im,_=a.load(); key=numeric_image_fingerprint(im)
        if key in seen: raise ValueError("duplicate development image")
        seen.add(key)
        by_image[fingerprint(im)]=b
    choice=_select_margin(val,[prior]*len(val) if strategy=="median" else saved["boxes"],p)
    if choice!=r["validation"][strategy]: raise ValueError("validation margin selection differs")
    if not choice["passed"] or choice["selected_margin_mm"] is None:
        raise ValueError("no validation-qualified ROI strategy")
    identity={"contract_sha256":digest(root/"contract.json"),"training_receipt_sha256":digest(root/"training.json"),
              "validation_boxes_sha256":r["validation_boxes_sha256"],"model_sha256":r["model_sha256"],
              "strategy":strategy,"margin_mm":choice["selected_margin_mm"]}
    return root,c,r,identity,by_image

def _box_receipt(image,canonical,policy,identity):
    native=canonical_box(image,canonical,inverse=True)
    lo,hi,fraction,ok=physical_bounds(image,native,margin_mm=identity["margin_mm"],max_roi_fraction=policy["max_roi_fraction"])
    if not ok: raise ValueError("predicted ROI exceeds frozen field-of-view fraction")
    return {"strategy":identity["strategy"],"source_sha256":fingerprint(image),"canonical_lps_box":list(canonical),
            "native_box":native.tolist(),"roi_start_xyz":lo.tolist(),"roi_stop_xyz":hi.tolist(),"roi_fraction":fraction,
            "margin_mm":identity["margin_mm"],"model_sha256":identity["model_sha256"],
            "scope":"LOCALIZATION_ONLY_REVIEW_REQUIRED"}

def _verify_box(image,q,policy,identity,prior):
    if identity["strategy"]=="median" and q.get("canonical_lps_box")!=prior:
        raise ValueError("median prior changed")
    actual=_box_receipt(image,q["canonical_lps_box"],policy,identity)
    if actual!=q: raise ValueError("localization receipt geometry or identity differs")
    return np.asarray(q["roi_start_xyz"]),np.asarray(q["roi_stop_xyz"])

def _fine_grid(image,q,policy,identity,prior,spec):
    lo,hi=_verify_box(image,q,policy,identity,prior)
    if int(np.prod(hi-lo))>spec["max_roi_voxels"]: raise ValueError("predicted crop exceeds voxel budget")
    high=crop(image,lo,hi)
    fine=high if spec["fine_spacing_mm"] is None else _grid(high,spec["fine_spacing_mm"],spec["max_roi_voxels"])
    return lo,hi,high,fine

def _prepare_fine(manifest,destination,locator,spec,*,reuse):
    root,c,r,ident,val_boxes=locator
    p=c["policy"]
    if spec["min_development_coverage"]<p["min_coverage"]:
        raise ValueError("fine coverage gate cannot weaken frozen localization gate")
    cases=load_manifest(manifest,verify=False)
    def producer(im,ref):
        # Reuse validation boxes from the checked localizer receipt. Training
        # cases use the frozen localizer on the image only.
        if spec["strategy"]=="median": q=_box_receipt(im,r["prior_box"],p,ident)
        elif (key:=fingerprint(im)) in val_boxes: q=_box_receipt(im,val_boxes[key],p,ident)
        else: q=predict_localization(im,root,strategy=spec["strategy"])
        lo,hi,high,fine=_fine_grid(im,q,p,ident,r["prior_box"],spec)
        score=coverage(ref,lo,hi)
        if min(score.values())<spec["min_development_coverage"]:
            raise ValueError("predicted development ROI fails coverage gate: "+json.dumps(score,sort_keys=True))
        original=crop(ref,lo,hi)
        labels=original if fine is high else resample_to(original,fine.spatial,fine.shape,order=0,max_voxels=spec["max_roi_voxels"])
        if not {1,2}<=set(map(int,np.unique(labels.data))): raise ValueError("fine grid lost a reference class")
        return fine,labels,{"localization":q,"coverage":score}
    identity={"locator":ident,"fine_spacing_mm":spec["fine_spacing_mm"],
              "min_development_coverage":spec["min_development_coverage"],"max_roi_voxels":spec["max_roi_voxels"]}
    return _publish_dev(destination,cases,digest(manifest),"BOX_FINE",producer,identity,reuse=reuse)

def _fine_config(root,dev,spec,*,reuse):
    """Optional checked local cache, built only from derived development data."""
    cfg={**spec["fine"]}
    if "cache_max_bytes" in spec:
        from .volume_cache import build_cache
        cache=root/"fine-cache"
        if not cache.exists():
            build_cache(dev,cache,max_bytes=spec["cache_max_bytes"])
        elif not reuse or cache.is_symlink():
            raise ValueError("unsafe or unexpected fine cache")
        cfg["cache_dir"]=str(cache)
    return _freeze_config(root,"fine",cfg)

def _fine_publication(root,dev,config,spec,device,*,reuse,verify_only=False):
    if "checkpoint_selection" not in spec:
        return _model_receipt(root,"fine",dev,config,device)
    import shutil,tempfile
    directory=root/"fine-run"
    selected=select_checkpoints(dev,directory,root/"fine-selection",spec["checkpoint_selection"],
                                 device=device,max_host_bytes=spec["max_host_bytes"],reuse=reuse,verify_only=verify_only)
    training=json.loads((directory/"contract.json").read_text())
    if training["configuration"]!=json.loads(config.read_text()) or training["device"]!=device:
        raise ValueError("selected fine model training policy differs")
    record={"stage":"fine","training_contract_sha256":digest(directory/"contract.json"),
            "last_checkpoint_sha256":digest(directory/f"epoch-{training['configuration']['policy']['epochs']:06d}"/"checkpoint.pt"),
            "development_sha256":digest(dev),"asset_sha256":selected["model_sha256"],
            "selection_sha256":digest(root/"fine-selection"/"selection.json"),
            "selected_epoch":selected["selected_epoch"]}
    asset=root/"fine.pt"; receipt=root/"fine-model.json"
    if receipt.exists():
        if not asset.is_file() or asset.is_symlink() or json.loads(receipt.read_text())!=record or digest(asset)!=record["asset_sha256"]:
            raise ValueError("selected fine publication differs")
        return record
    if verify_only or asset.exists() or asset.is_symlink():
        raise ValueError("incomplete fine model publication")
    with tempfile.TemporaryDirectory(prefix=".fine-selected-",dir=root) as d:
        tmp=Path(d)/"model.pt"; shutil.copyfile(root/"fine-selection"/"model.pt",tmp)
        if digest(tmp)!=record["asset_sha256"]: raise ValueError("selected model copy differs")
        os.rename(tmp,asset)
    dump_json(receipt,record); return record

def train_box_cascade(manifest,localizer,specification,directory,*,device="cpu",reuse=False,max_epochs_this_run=None):
    spec=json.loads(Path(specification).read_text()); _spec(spec)
    if max_epochs_this_run is not None and (type(max_epochs_this_run)is not int or max_epochs_this_run<1):
        raise ValueError("positive bounded epoch count required")
    device=resolve_device(device); locator=_check_localizer(manifest,localizer,spec["strategy"])
    root=Path(directory).absolute()
    contract={"schema":"eonmedimage.ai.box-cascade.v1","dataset_sha256":digest(manifest),
              "localizer":str(locator[0]),"localizer_identity":locator[3],"specification":spec,"device":device,"code":_code()}
    if root.is_symlink(): raise ValueError("unsafe box cascade root")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("box cascade contract differs")
    else: root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    lock=root/"RUNNING.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        dev=_prepare_fine(manifest,root/"fine-dev",locator,spec,reuse=reuse)
        config=_fine_config(root,dev,spec,reuse=reuse)
        progress=train_patches(dev,config,root/"fine-run",device=device,resume=reuse,max_epochs_this_run=max_epochs_this_run)
        if progress["state"]!="TRAINED_NOT_HELD_OUT_QUALIFIED":
            if (root/"training-receipt.json").exists(): raise ValueError("partial training conflicts with published model")
            return {"state":"CHECKPOINTED","completed_epochs":progress["completed_epochs"],
                    "target_epochs":progress["target_epochs"],"training_contract_sha256":progress["contract_sha256"],
                    "scope":"fine optimization incomplete; no model selection or held-out inference"}
        record=_fine_publication(root,dev,config,spec,device,reuse=reuse)
        result={"state":"TRAINED_NOT_HELD_OUT_QUALIFIED","contract_sha256":digest(root/"contract.json"),
                "fine_data_receipt_sha256":digest(dev.parent/"receipt.json"),"fine_model":record,
                "scope":"frozen image-derived box and fine model; no held-out qualification"}
        path=root/"training-receipt.json"
        if path.exists():
            if json.loads(path.read_text())!=result: raise ValueError("fine training receipt differs")
        else: dump_json(path,result)
        return result
    finally: lock.unlink(missing_ok=True)

def _checked_training(manifest,directory):
    root=Path(directory).absolute()
    if root.is_symlink() or (root/"RUNNING.lock").exists() or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("unsafe or active fine study")
    c=json.loads((root/"contract.json").read_text()); s=c["specification"]; _spec(s)
    if c["schema"]!="eonmedimage.ai.box-cascade.v1" or c["dataset_sha256"]!=digest(manifest) or c["code"]!=_code():
        raise ValueError("fine study identity differs")
    locator=_check_localizer(manifest,c["localizer"],s["strategy"])
    if locator[3]!=c["localizer_identity"]: raise ValueError("localizer changed after fine training")
    r=json.loads((root/"training-receipt.json").read_text())
    if r["state"]!="TRAINED_NOT_HELD_OUT_QUALIFIED" or r["contract_sha256"]!=digest(root/"contract.json") or r["fine_data_receipt_sha256"]!=digest(root/"fine-dev"/"receipt.json"):
        raise ValueError("fine training receipt differs")
    dev=root/"fine-dev"/"dataset.json"; cfg=root/"fine-train.json"
    expected_config={**s["fine"],"development_only":True}
    if "cache_max_bytes" in s: expected_config["cache_dir"]=str(root/"fine-cache")
    if json.loads(cfg.read_text())!=expected_config:
        raise ValueError("fine training policy differs from frozen study")
    derived=json.loads((dev.parent/"receipt.json").read_text())
    expected={"locator":locator[3],"fine_spacing_mm":s["fine_spacing_mm"],
              "min_development_coverage":s["min_development_coverage"],"max_roi_voxels":s["max_roi_voxels"]}
    if derived.get("stage")!="BOX_FINE" or derived.get("source_manifest_sha256")!=digest(manifest) or derived.get("manifest_sha256")!=digest(dev) or derived.get("identity")!=expected:
        raise ValueError("derived fine data receipt differs")
    if not (root/"fine.pt").is_file() or not (root/"fine-model.json").is_file(): raise ValueError("missing frozen fine model")
    # Independently check the derived data manifest and every derived asset.
    dev_cases=load_manifest(dev)
    if {a.id:(a.group,a.split) for a in dev_cases}!={a.id:(a.group,a.split) for a in load_manifest(manifest,verify=False) if a.split!="test"}:
        raise ValueError("fine development case split differs")
    if "cache_max_bytes" in s:
        cache=root/"fine-cache"
        tc=json.loads((root/"fine-run"/"contract.json").read_text())
        if cache.is_symlink() or tc["cache_sha256"]!=digest(cache/"manifest.json"):
            raise ValueError("fine cache manifest differs")
        from .volume_cache import CachedCase
        for a in dev_cases: CachedCase(cache,dev,a.id)
    record=_fine_publication(root,dev,cfg,s,c["device"],reuse=True,verify_only=True)
    if record!=r["fine_model"]: raise ValueError("fine model receipt differs")
    return root,c,s,locator,r

def _whole_grid_prediction(image,q,fine_predict,locator,spec):
    _,c,r,ident,_=locator
    if int(np.prod(image.shape))>spec["max_output_voxels"]: raise ValueError("original grid exceeds output budget")
    lo,hi,high,fine=_fine_grid(image,q,c["policy"],ident,r["prior_box"],spec)
    local=aligned(fine,fine_predict(fine))
    if not set(map(int,np.unique(local.data)))<={0,1,2}: raise ValueError("unexpected fine output label")
    # Empty predictions are scientifically meaningful failures; retain them.
    mapped=local if fine is high else resample_to(local,high.spatial,high.shape,order=0,max_voxels=spec["max_roi_voxels"])
    full=np.zeros(image.shape,np.uint8)
    full[tuple(slice(a,b) for a,b in zip(lo,hi))]=mapped.data
    pred=image.with_data(full,"label")
    touched=[]
    for ax in range(3):
        for face,artificial in ((0,lo[ax]>0),(-1,hi[ax]<image.shape[ax])):
            if artificial and np.any(np.take(mapped.data,face,axis=ax)>0): touched.append([ax,face])
    geo={"source_sha256":fingerprint(image),"prediction_sha256":fingerprint(pred),
         "roi_start_xyz":lo.tolist(),"roi_stop_xyz":hi.tolist(),"roi_fraction":q["roi_fraction"],
         "artificial_boundary_touches":touched,"scope":"BOX_FINE_CANDIDATE_REVIEW_REQUIRED"}
    return pred,geo

def _report(manifest,root,c,s,locator,r,*,reuse,verify_only):
    test=[a for a in load_manifest(manifest) if a.split=="test"]
    if not test: raise ValueError("missing held-out cases")
    identity=locator[3]; lp=locator[1]["policy"]; prior=locator[2]["prior_box"]
    asset=r["fine_model"]["asset_sha256"]
    model=ModelSpec("box-cascade",s["strategy"]+"-TLFL","1",_sha({"localizer":identity,"fine":asset}),"CT_BODY",(1,2),(1,2))
    configuration={"strategy":s["strategy"],"localizer":identity,"fine_asset_sha256":asset,"study_contract_sha256":digest(root/"contract.json")}
    dest=root/"test"
    if dest.is_symlink(): raise ValueError("unsafe test output")
    if not verify_only: dest.mkdir(exist_ok=reuse)
    fine=None; rows=[]
    for a in test:
        try:
            im,ref=a.load(); pack=dest/a.id
            if pack.exists():
                if not reuse: raise FileExistsError(pack)
                report=check_evidence(pack); run=json.loads((pack/"run.json").read_text())
                cfg=json.loads((pack/"configuration.json").read_text())
                if run["model"]!=model.to_dict() or cfg!=configuration or run["device_requested"]!=c["device"] or run.get("parent_evidence_sha256") is not None or (pack/"review.json").exists() or report["input_sha256"]!=fingerprint(im) or report["ground_truth_sha256"]!=fingerprint(ref) or report["policy"]!={"min_dice":s["min_test_dice"],"max_components":{}}:
                    raise ValueError("cached held-out pack identity differs")
                aux=json.loads((pack/"auxiliary.json").read_text())
                q=aux["localization"]; geo=aux["geometry"]
                pred=read_volume(pack/"prediction.npz","label")
            else:
                if verify_only: raise ValueError("missing held-out pack")
                # Reuse an existing image-only locator prediction without
                # re-running the locator; never use prior test scores to pick it.
                cached=locator[0]/"test-predictions"/f"{s['strategy']}-{a.id}.json"
                if cached.is_file():
                    if cached.is_symlink() or cached.parent.is_symlink(): raise ValueError("unsafe cached localization")
                    q=json.loads(cached.read_text())
                    _verify_box(im,q,lp,identity,prior)
                elif s["strategy"]=="median": q=_box_receipt(im,prior,lp,identity)
                else: q=predict_localization(im,locator[0],strategy=s["strategy"])
                if fine is None: fine=_predictor(root,"fine",s["fine"],c["device"],s["max_host_bytes"],asset)
                pred,geo=_whole_grid_prediction(im,q,fine,locator,s)
                write_evidence(pack,im,pred,model,ground_truth=ref,min_dice=s["min_test_dice"],device=c["device"],
                               configuration=configuration,auxiliary={"localization":q,"geometry":geo})
                report=check_evidence(pack)
            lo,hi=_verify_box(im,q,lp,identity,prior)
            if geo["roi_start_xyz"]!=lo.tolist() or geo["roi_stop_xyz"]!=hi.tolist(): raise ValueError("fine and localization ROI differ")
            g=check_geometry(im,pred,geo,max_roi_fraction=lp["max_roi_fraction"])
            cov=coverage(ref,lo,hi)
            passed=report["passed"] and not g["artificial_boundary_touches"] and min(cov.values())>=lp["min_coverage"]
            rows.append({"case":a.id,"passed":bool(passed),"coverage":cov,"roi_fraction":g["roi_fraction"],
                         "artificial_boundary_touches":g["artificial_boundary_touches"],"metrics":report["metrics"],
                         "evidence_sha256":digest(pack/"manifest.json")})
        except Exception as exc:
            rows.append({"case":a.id,"passed":False,"error_type":type(exc).__name__})
    return {"passed":all(a["passed"] for a in rows),"strategy":s["strategy"],"cases":rows,"case_count":len(rows),
            "training_receipt_sha256":digest(root/"training-receipt.json"),
            "scope":"original-grid segmentation and ROI gates, not external clinical accuracy"}

def evaluate_box_cascade(manifest,directory,*,reuse=False,verify_only=False):
    root,c,s,locator,r=_checked_training(manifest,directory)
    lock=root/"RUNNING.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        result=_report(manifest,root,c,s,locator,r,reuse=reuse or verify_only,verify_only=verify_only)
        if not verify_only: dump_json(root/"test-result.json",result)
        return result
    finally: lock.unlink(missing_ok=True)

def compare_box_cascades(manifest,median,learned,*,bootstrap_samples=2000,seed=0):
    """Audit existing matched test packs; never train or infer in a comparison."""
    from .experiments import compare_studies
    a,ac,ap,al,ar=_checked_training(manifest,median)
    b,bc,bp,bl,br=_checked_training(manifest,learned)
    if ap["strategy"]!="median" or bp["strategy"]!="learned" or {k:v for k,v in ap.items() if k!="strategy"}!={k:v for k,v in bp.items() if k!="strategy"} or ac["device"]!=bc["device"] or ac["code"]!=bc["code"]:
        raise ValueError("matched predeclared fine training and two locator strategies required")
    ai,bi=al[3],bl[3]
    if any(ai[k]!=bi[k] for k in ("contract_sha256","training_receipt_sha256","model_sha256","validation_boxes_sha256")):
        raise ValueError("comparison requires the same frozen locator")
    x=evaluate_box_cascade(manifest,a,verify_only=True); y=evaluate_box_cascade(manifest,b,verify_only=True)
    paired=compare_studies(manifest,a/"test",{"learned":b/"test"},bootstrap_samples=bootstrap_samples,seed=seed)
    return {"passed":x["passed"] and y["passed"] and paired["passed"],"median":x,"learned":y,
            "paired":paired,"scope":"matched training-budget comparison; no model selection using test results"}
