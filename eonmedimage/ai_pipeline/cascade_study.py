"""Train a real coarse/fine patch cascade; final test remains on original CTA.

Development labels are used for supervision and a crop-coverage gate only,
never to locate or enlarge a predicted ROI. This is an internal comparison,
not external clinical validation. Coarse training predictions are in-sample;
cross-fitted development predictions would be a separate experiment.
"""
import hashlib,json,os,shutil,tempfile
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from ..io.volume import write_volume
from ..preprocessing import crop,resample_to
from .contracts import ModelSpec,fingerprint
from .dataset import load_manifest
from .cascade import coarse_image,predicted_roi,coarse_to_fine
from .patch_training import train_patches,export_patch_model,_read_epochs,_code_identity
from .streaming import streaming_infer
from .evidence import write_evidence,check_evidence
from .localization import check_geometry
from .roi_calibration import candidates,calibrate_roi,reuse_validation_predictor

def _sha(doc):
    return hashlib.sha256(json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def _policy(spec):
    required={"coarse","fine","roi","min_development_coverage","min_test_dice","max_host_bytes"}
    if not isinstance(spec,dict) or not required<=set(spec) or set(spec)-required-{"roi_candidates"}:
        raise ValueError("explicit two training configurations, ROI and frozen gates required")
    r=spec["roi"]
    if not {"coarse_spacing_mm","fine_spacing_mm","margin_mm","max_voxels"}<=set(r) or set(r)-{"coarse_spacing_mm","fine_spacing_mm","margin_mm","max_voxels","max_roi_fraction","component_policy"}:
        raise ValueError("explicit shared ROI geometry policy required")
    if not np.isfinite([spec["min_development_coverage"],spec["min_test_dice"]]).all() or not 0<spec["min_development_coverage"]<=1 or not 0<=spec["min_test_dice"]<=1:
        raise ValueError("invalid frozen coverage/Dice thresholds")
    if type(spec["max_host_bytes"])is not int or spec["max_host_bytes"]<1:
        raise ValueError("explicit host memory budget required")
    for name,n in (("coarse",2),("fine",3)):
        cfg=spec[name]
        if set(cfg)!={"model","policy"} or cfg["model"]["classes"]!=n:
            raise ValueError("coarse foreground union and fine TL/FL training required")
        if cfg["policy"]["loss"].get("thin_ids"): raise ValueError("Graz has no thin-structure annotations")
    if "roi_candidates" in spec: candidates(r,spec["roi_candidates"])
    return r

def _freeze_config(root,name,cfg):
    doc={**cfg,"development_only":True}
    path=root/f"{name}-train.json"
    if path.exists():
        if json.loads(path.read_text())!=doc: raise ValueError("training policy changed")
    else: dump_json(path,doc)
    return path

def _dev_ids(cases):
    return {c.id:(c.group,c.split) for c in cases if c.split!="test"}

def _publish_dev(destination,cases,source_hash,stage,producer,identity,*,reuse):
    root=Path(destination)
    expected=_dev_ids(cases)
    if not expected or {s for _,s in expected.values()}!={"train","validation"}: raise ValueError("development groups required")
    for c in cases:
        if c.split!="test" and (digest(c.image)!=c.image_sha256 or digest(c.reference)!=c.reference_sha256):
            raise ValueError("development source bytes changed")
    if root.exists():
        if not reuse or root.is_symlink(): raise FileExistsError(root)
        receipt=json.loads((root/"receipt.json").read_text())
        if receipt["source_manifest_sha256"]!=source_hash or receipt["identity"]!=identity or receipt["stage"]!=stage or receipt["manifest_sha256"]!=digest(root/"dataset.json"):
            raise ValueError("development data receipt differs")
        if _dev_ids(load_manifest(root/"dataset.json"))!=expected: raise ValueError("development split mismatch")
        return root/"dataset.json"
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eon-cascade-dev-",dir=root.parent) as d:
        temp=Path(d)/"data"; temp.mkdir(); rows=[]; details=[]
        # Deliberately skip loading all test images and labels during training.
        for c in cases:
            if c.split=="test": continue
            image,ref=c.load()
            im,lab,detail=producer(image,ref)
            if im.shape!=lab.shape or not im.spatial.same(lab.spatial) or not lab.data.any():
                raise ValueError("invalid derived development label grid")
            folder=temp/c.id; folder.mkdir()
            p=folder/"image.npz"; q=folder/"reference.npz"
            write_volume(im,p); write_volume(lab,q)
            rows.append({"id":c.id,"group":c.group,"split":c.split,"image":p.relative_to(temp).as_posix(),
                         "reference":q.relative_to(temp).as_posix(),"image_sha256":digest(p),"reference_sha256":digest(q)})
            details.append({"case":c.id,**detail})
        manifest=temp/"dataset.json"; dump_json(manifest,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
        if _dev_ids(load_manifest(manifest))!=expected: raise ValueError("development split mismatch")
        dump_json(temp/"receipt.json",{"stage":stage,"source_manifest_sha256":source_hash,"manifest_sha256":digest(manifest),
                                       "identity":identity,"details":details})
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(temp,root)
    return root/"dataset.json"

def prepare_coarse(manifest,destination,roi,*,reuse=False):
    cases=load_manifest(manifest,verify=False)
    def producer(image,ref):
        if set(np.unique(ref.data))!={0,1,2}: raise ValueError("explicit TL/FL references required")
        low=coarse_image(image,roi["coarse_spacing_mm"],roi["max_voxels"])
        union=ref.with_data((ref.data>0).astype(np.uint8),"label")
        lab=resample_to(union,low.spatial,low.shape,order=0,max_voxels=roi["max_voxels"])
        return low,lab,{"source_sha256":fingerprint(image),"shape":list(low.shape)}
    return _publish_dev(destination,cases,digest(manifest),"COARSE",producer,roi,reuse=reuse)

def prepare_fine(manifest,destination,roi,coarse_predict,*,coarse_asset_sha256,min_coverage,reuse=False):
    if not 0<min_coverage<=1 or not callable(coarse_predict) or not isinstance(coarse_asset_sha256,str) or len(coarse_asset_sha256)!=64:
        raise ValueError("frozen coarse model and positive development coverage gate required")
    cases=load_manifest(manifest,verify=False)
    def producer(image,ref):
        low=coarse_image(image,roi["coarse_spacing_mm"],roi["max_voxels"])
        pred=coarse_predict(low) # no reference passed to predictor
        lo,hi,high,fine=predicted_roi(image,low,pred,roi_labels=[1],margin_mm=roi["margin_mm"],
                   max_voxels=roi["max_voxels"],fine_spacing_mm=roi["fine_spacing_mm"],max_roi_fraction=roi.get("max_roi_fraction",1.),component_policy=roi.get("component_policy"))
        original=crop(ref,lo,hi); coverage={}
        for k in (1,2):
            total=int(np.count_nonzero(ref.data==k))
            kept=int(np.count_nonzero(original.data==k))
            coverage[str(k)]=kept/total if total else 0.
        # Do not expand ROI using the reference, even after a failed gate.
        if min(coverage.values())<min_coverage: raise ValueError("predicted development ROI fails coverage gate: "+json.dumps(coverage,sort_keys=True))
        label=resample_to(original,fine.spatial,fine.shape,order=0,max_voxels=roi["max_voxels"])
        if not {1,2}<=set(map(int,np.unique(label.data))): raise ValueError("fine grid lost a required reference class")
        return fine,label,{"roi_start":lo.tolist(),"roi_stop":hi.tolist(),"coverage":coverage,
                            "coarse_prediction_sha256":fingerprint(pred),"roi_fraction":float(np.prod(hi-lo)/np.prod(image.shape))}
    ident={"roi":roi,"coarse_asset_sha256":coarse_asset_sha256,"min_coverage":min_coverage}
    return _publish_dev(destination,cases,digest(manifest),"FINE",producer,ident,reuse=reuse)

def _model_receipt(root,name,dev,config,device):
    import torch
    directory=root/f"{name}-run"; file=root/f"{name}.pt"; path=root/f"{name}-model.json"
    train_contract=json.loads((directory/"contract.json").read_text())
    if train_contract["dataset_sha256"]!=digest(dev) or train_contract["configuration"]!=json.loads(config.read_text()) or train_contract["device"]!=device or train_contract["code"]!=_code_identity():
        raise ValueError("trained model does not bind development data/configuration")
    epochs,_,state=_read_epochs(directory,digest(directory/"contract.json"),torch)
    if state is None or len(epochs)!=train_contract["configuration"]["policy"]["epochs"]: raise ValueError("incomplete model")
    record={"stage":name,"training_contract_sha256":digest(directory/"contract.json"),
            "last_checkpoint_sha256":digest(epochs[-1]/"checkpoint.pt"),"development_sha256":digest(dev)}
    if path.exists():
        saved=json.loads(path.read_text())
        if {**record,"asset_sha256":digest(file)}!=saved: raise ValueError("model publication differs")
        return saved
    if file.exists(): raise ValueError("orphan model; inspect before adopting")
    result=export_patch_model(directory,file)
    record["asset_sha256"]=result["model_sha256"]; dump_json(path,record)
    return record

def _predictor(root,name,config,device,budget,asset):
    import torch
    file=root/f"{name}.pt"
    if digest(file)!=asset: raise ValueError("model asset changed")
    model=torch.jit.load(str(file),map_location="cpu").eval()
    p=config["policy"]
    def predict(image):
        return streaming_infer(image,model,classes=config["model"]["classes"],roi_size=tuple(p["patch_size"]),
                               mean=p["mean"],std=p["std"],device=device,max_host_bytes=budget)
    return predict

def train_cascade(manifest,specification,directory,*,device="cpu",reuse=False):
    """Persistent development training. No held-out inference occurs here."""
    from .contracts import resolve_device
    device=resolve_device(device)
    spec=json.loads(Path(specification).read_text()); roi=_policy(spec)
    root=Path(directory).absolute()
    contract={"schema":"eonmedimage.ai.cascade-study.v1","manifest_sha256":digest(manifest),
              "specification":spec,"device":device,
              "implementation":{p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name("cascade.py"),Path(__file__).with_name("streaming.py"),Path(__file__).with_name("localization.py"),Path(__file__).with_name("roi_calibration.py")]}}
    if root.is_symlink(): raise ValueError("unsafe cascade directory")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("changed cascade contract")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    cases=load_manifest(manifest,verify=False)
    if not any(c.split=="test" for c in cases): raise ValueError("source manifest requires untouched test groups")
    lock=root/"CASCADE.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        cdev=prepare_coarse(manifest,root/"coarse-dev",roi,reuse=reuse)
        cconfig=_freeze_config(root,"coarse",spec["coarse"])
        train_patches(cdev,cconfig,root/"coarse-run",device=device,resume=reuse)
        cmodel=_model_receipt(root,"coarse",cdev,cconfig,device)
        coarse=_predictor(root,"coarse",spec["coarse"],device,spec["max_host_bytes"],cmodel["asset_sha256"])
        selection=None
        if "roi_candidates" in spec:
            selection=calibrate_roi(manifest,root/"roi-calibration",roi,spec["roi_candidates"],coarse,
                                    coarse_asset_sha256=cmodel["asset_sha256"],min_coverage=spec["min_development_coverage"],reuse=reuse)
            if not selection["passed"]: raise ValueError("no validation ROI candidate passed frozen coverage and size gates")
            roi=selection["selected_policy"]
            coarse=reuse_validation_predictor(root/"roi-calibration",cmodel["asset_sha256"],coarse)
        fdev=prepare_fine(manifest,root/"fine-dev",roi,coarse,coarse_asset_sha256=cmodel["asset_sha256"],
                          min_coverage=spec["min_development_coverage"],reuse=reuse)
        fconfig=_freeze_config(root,"fine",spec["fine"])
        train_patches(fdev,fconfig,root/"fine-run",device=device,resume=reuse)
        fmodel=_model_receipt(root,"fine",fdev,fconfig,device)
        result={"state":"TRAINED_NOT_HELD_OUT_QUALIFIED","contract_sha256":digest(root/"contract.json"),
                "models":{"coarse":cmodel,"fine":fmodel},
                "effective_roi":roi,"roi_selection_sha256":digest(root/"roi-calibration"/"selection.json") if selection is not None else None,
                "scope":"development-only cascade; in-sample coarse training ROIs; no held-out scoring"}
        dump_json(root/"training-receipt.json",result); return result
    finally: lock.unlink(missing_ok=True)

def evaluate_cascade(manifest,directory,*,reuse=False):
    """Frozen models; original whole-grid scoring, no ground-truth crop."""
    root=Path(directory).absolute()
    if root.is_symlink() or (root/"CASCADE.lock").exists() or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("unsafe or active cascade study")
    contract=json.loads((root/"contract.json").read_text()); spec=contract["specification"]; roi=_policy(spec)
    if contract["manifest_sha256"]!=digest(manifest) or any(digest(Path(__file__).with_name(k))!=v for k,v in contract["implementation"].items()):
        raise ValueError("source or implementation changed")
    receipt=json.loads((root/"training-receipt.json").read_text())
    if receipt["state"]!="TRAINED_NOT_HELD_OUT_QUALIFIED" or receipt["contract_sha256"]!=digest(root/"contract.json"):
        raise ValueError("both models must be frozen first")
    # Verify original source split and duplicate numeric content before scoring.
    cases=[c for c in load_manifest(manifest) if c.split=="test"]
    if not cases: raise ValueError("missing held-out groups")
    for name in ("coarse","fine"):
        if not (root/f"{name}.pt").is_file() or not (root/f"{name}-model.json").is_file():
            raise ValueError("missing frozen model publication")
        if _model_receipt(root,name,root/f"{name}-dev"/"dataset.json",root/f"{name}-train.json",contract["device"])!=receipt["models"][name]:
            raise ValueError("model receipt mismatch")
    identity={k:v["asset_sha256"] for k,v in receipt["models"].items()}
    if "roi_candidates" in spec:
        # Recompute selection from immutable cached validation predictions,
        # never invoke a trained model or read test labels to choose policy.
        cached_only=lambda v: (_ for _ in ()).throw(ValueError("missing frozen validation prediction"))
        selection=calibrate_roi(manifest,root/"roi-calibration",roi,spec["roi_candidates"],cached_only,
                               coarse_asset_sha256=identity["coarse"],min_coverage=spec["min_development_coverage"],reuse=True)
        if not selection["passed"] or receipt["roi_selection_sha256"]!=digest(root/"roi-calibration"/"selection.json") or receipt["effective_roi"]!=selection["selected_policy"]:
            raise ValueError("frozen validation ROI selection differs")
        roi=selection["selected_policy"]
    elif receipt.get("effective_roi")!=roi or receipt.get("roi_selection_sha256") is not None:
        raise ValueError("fixed ROI policy differs")
    model=ModelSpec("cascade","coarse-fine-TLFL","1",_sha(identity),"CT_BODY",(1,2),(1,2))
    configuration={"models":identity,"roi":roi,"study_contract_sha256":digest(root/"contract.json")}
    dest=root/"test"; dest.mkdir(exist_ok=reuse)
    lock=root/"EVAL.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        coarse=_predictor(root,"coarse",spec["coarse"],contract["device"],spec["max_host_bytes"],identity["coarse"])
        fine=_predictor(root,"fine",spec["fine"],contract["device"],spec["max_host_bytes"],identity["fine"])
        rows=[]
        for c in cases:
            try:
                image,ref=c.load(); pack=dest/c.id
                if pack.exists():
                    if not reuse: raise FileExistsError(pack)
                    report=check_evidence(pack)
                    geometry_path=pack/"auxiliary.json"
                    geometry=json.loads(geometry_path.read_text())["geometry"]
                    from ..io.volume import read_volume
                    check_geometry(image,read_volume(pack/"prediction.npz","label"),geometry,max_roi_fraction=roi.get("max_roi_fraction",1.))
                    if geometry["prediction_sha256"]!=report["prediction_sha256"] or geometry["source_sha256"]!=report["input_sha256"]:
                        raise ValueError("cascade geometry receipt differs")
                    run=json.loads((pack/"run.json").read_text()); saved=json.loads((pack/"configuration.json").read_text())
                    if run["model"]!=model.to_dict() or run["device_requested"]!=contract["device"] or saved!=configuration or report["input_sha256"]!=fingerprint(image) or report["ground_truth_sha256"]!=fingerprint(ref) or report["policy"]!={"min_dice":spec["min_test_dice"],"max_components":{}}:
                        raise ValueError("held-out pack identity differs")
                else:
                    pred,geometry=coarse_to_fine(image,coarse,fine,roi_labels=[1],output_labels=[1,2],**roi)
                    write_evidence(pack,image,pred,model,ground_truth=ref,min_dice=spec["min_test_dice"],
                                   device=contract["device"],configuration=configuration,auxiliary={"geometry":geometry})
                    report=check_evidence(pack)
                    check_geometry(image,pred,geometry,max_roi_fraction=roi.get("max_roi_fraction",1.))
                # A crop flag is a structural warning, not a Dice substitute.
                rows.append({"case":c.id,"passed":report["passed"] and not geometry["artificial_boundary_touches"],"metrics":report["metrics"],
                             "artificial_boundary_touches":geometry["artificial_boundary_touches"],
                             "evidence_sha256":digest(pack/"manifest.json")})
            except Exception as exc:
                rows.append({"case":c.id,"passed":False,"error_type":type(exc).__name__})
        result={"passed":all(r["passed"] for r in rows),"cases":rows,"case_count":len(cases),
                "training_receipt_sha256":digest(root/"training-receipt.json"),
                "scope":"original-grid held-out TL/FL comparison; no external generalization claim"}
        dump_json(root/"test-result.json",result); return result
    finally: lock.unlink(missing_ok=True)
