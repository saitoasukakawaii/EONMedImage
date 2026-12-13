"""Validation-volume checkpoint selection with independently replayable receipts.

No optimization or test-set access occurs here. All candidate epochs are
specified before the selection run; each existing candidate prediction is
checked and reused. The output is a development-selected model, not a
held-out accuracy claim.
"""
import json,os,tempfile
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume,write_volume
from .contracts import aligned,fingerprint,normalize_device,resolve_device,numeric_image_fingerprint
from .dataset import load_manifest
from .patch_training import _model,_read_epochs,_code_identity
from .streaming import streaming_infer

def validate_policy(policy,epochs=None):
    if not isinstance(policy,dict) or set(policy)!={"candidate_epochs","include_patch_best"}:
        raise ValueError("explicit candidate epochs and patch-best inclusion required")
    es=policy["candidate_epochs"]; inc=policy["include_patch_best"]
    if not isinstance(es,list) or len(es)>16 or any(type(e)is not int or e<1 for e in es) or len(set(es))!=len(es) or type(inc)is not bool or not (es or inc):
        raise ValueError("one to sixteen explicit distinct epochs or patch-best required")
    if epochs is not None and any(e>epochs for e in es): raise ValueError("candidate epoch beyond training budget")

def _code():
    root=Path(__file__).parent
    return {name:digest(root/name) for name in ("checkpoint_selection.py","streaming.py","contracts.py","dataset.py","patch_training.py")}

def _counts(pred,ref):
    if pred.kind!="label" or ref.kind!="label" or pred.shape!=ref.shape or not pred.spatial.same(ref.spatial):
        raise ValueError("aligned validation labels required")
    if not set(map(int,np.unique(pred.data)))<={0,1,2} or set(map(int,np.unique(ref.data)))-{0,1,2}:
        raise ValueError("explicit TL/FL vocabulary required")
    out={}
    for k in (1,2):
        a=pred.data==k; b=ref.data==k
        n=int(b.sum()); m=int(a.sum())
        if not n: raise ValueError("validation reference missing required lumen class")
        tp=int(np.count_nonzero(a&b))
        out[str(k)]={"tp":tp,"fp":m-tp,"fn":n-tp,"reference_voxels":n,
                     "predicted_voxels":m,"dice":2.*tp/(m+n)}
    return out

def _aggregate(rows):
    # Equally weight patient groups, then classes. Retain all cases;
    # no complete-case filtering of low scores or empty predictions.
    groups={}
    for r in rows:
        groups.setdefault(r["group"],[]).append(r["counts"])
    per_class={str(k):float(np.mean([np.mean([r[str(k)]["dice"] for r in cases]) for cases in groups.values()])) for k in (1,2)}
    return {"groups":len(groups),"class_mean_dice":per_class,
            "min_class_mean_dice":min(per_class.values()),"macro_dice":float(np.mean(list(per_class.values())))}

def _safe_dir(path):
    if path.is_symlink() or not path.is_dir() or any(p.is_symlink() for p in path.iterdir()):
        raise ValueError("unsafe selection directory")

def _publish_prediction(pack,pred,row):
    with tempfile.TemporaryDirectory(prefix=".validation-",dir=pack.parent) as d:
        stage=Path(d)/"case"; stage.mkdir()
        write_volume(pred,stage/"prediction.npz")
        dump_json(stage/"receipt.json",{**row,"prediction_sha256":fingerprint(pred),
                                      "prediction_file_sha256":digest(stage/"prediction.npz")})
        if pack.exists() or pack.is_symlink(): raise FileExistsError(pack)
        os.rename(stage,pack)

def select_checkpoints(manifest,training_dir,destination,policy,*,device="cpu",max_host_bytes=4_000_000_000,
                       reuse=False,verify_only=False):
    """Select from completed patch checkpoints on whole derived validation grids.

    Objective: maximize the smaller of the two group-mean class Dice
    scores, then macro Dice, then prefer the earlier epoch. No training,
    test inference, clinical gate relaxation, or hyperparameter search.
    verify_only checks existing masks and model identity without inference.
    """
    import torch
    device=normalize_device(device)
    if not verify_only: device=resolve_device(device)
    if type(max_host_bytes)is not int or max_host_bytes<1: raise ValueError("positive inference memory budget required")
    tr=Path(training_dir).absolute(); _safe_dir(tr)
    if (tr/"RUNNING.lock").exists(): raise ValueError("training is active")
    tc=json.loads((tr/"contract.json").read_text())
    if tc.get("schema")!="eonmedimage.ai.patch-training.v1" or tc["dataset_sha256"]!=digest(manifest) or tc["code"]!=_code_identity():
        raise ValueError("training dataset or implementation differs")
    config=tc["configuration"]; train_policy=config["policy"]
    if config["model"]["classes"]!=3: raise ValueError("selection requires explicit background/TL/FL classes")
    budget=train_policy["epochs"]; validate_policy(policy,budget)
    epochs,history,state=_read_epochs(tr,digest(tr/"contract.json"),torch)
    if not state or len(epochs)!=budget: raise ValueError("completed training required")
    patch_best=min(history,key=lambda r:(r["validation_loss"],r["epoch"]))["epoch"]
    candidate=sorted(set(policy["candidate_epochs"])|({patch_best} if policy["include_patch_best"] else set()))
    all_cases=load_manifest(manifest,verify=False)
    val=[a for a in all_cases if a.split=="validation"]
    if not val: raise ValueError("validation groups required")
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.checkpoint-selection.v1","dataset_sha256":digest(manifest),
              "training_contract_sha256":digest(tr/"contract.json"),"last_checkpoint_receipt_sha256":digest(epochs[-1]/"receipt.json"),
              "policy":policy,"candidate_epochs":candidate,"patch_best_epoch":patch_best,"device":device,
              "max_host_bytes":max_host_bytes,"code":_code()}
    if root.is_symlink(): raise ValueError("unsafe selection root")
    if root.exists():
        _safe_dir(root)
        if not (reuse or verify_only) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("selection contract differs")
    elif verify_only: raise ValueError("missing frozen selection")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    lock=root/"SELECT.lock"
    if lock.exists() or lock.is_symlink(): raise ValueError("selection is active")
    with lock.open("x") as stream: stream.write(str(os.getpid()))
    try:
        # Check numeric uniqueness within validation, without opening any
        # training or test images. Training already checked its dataset.
        seen=set()
        for a in val:
            im,ref=a.load(); key=numeric_image_fingerprint(im)
            if key in seen: raise ValueError("duplicate validation image")
            seen.add(key)
        results=[]
        for ep in candidate:
            cp=epochs[ep-1]/"checkpoint.pt"; cp_sha=digest(cp)
            folder=root/f"epoch-{ep:06d}"
            if folder.exists(): _safe_dir(folder)
            elif verify_only: raise ValueError("missing frozen candidate")
            else: folder.mkdir()
            rows=[]; model=None
            for a in val:
                im,ref=a.load(); pack=folder/a.id
                row={"epoch":ep,"checkpoint_sha256":cp_sha,"case":a.id,"group":a.group,
                     "input_sha256":fingerprint(im),"reference_sha256":fingerprint(ref),"contract_sha256":digest(root/"contract.json")}
                if pack.exists():
                    _safe_dir(pack)
                    if set(p.name for p in pack.iterdir())!={"prediction.npz","receipt.json"}:
                        raise ValueError("candidate evidence file set differs")
                    saved=json.loads((pack/"receipt.json").read_text())
                    if any(saved.get(k)!=v for k,v in row.items()) or saved["prediction_file_sha256"]!=digest(pack/"prediction.npz"):
                        raise ValueError("cached validation prediction identity differs")
                    pred=aligned(im,read_volume(pack/"prediction.npz","label"))
                    if saved["prediction_sha256"]!=fingerprint(pred):
                        raise ValueError("cached validation prediction content differs")
                else:
                    if verify_only: raise ValueError("missing frozen validation prediction")
                    if model is None:
                        ck=torch.load(cp,map_location="cpu",weights_only=True)
                        if ck["epoch"]!=ep or ck["contract_sha256"]!=tc_digest(contract) or ck["history"]!=history[:ep]:
                            raise ValueError("candidate checkpoint identity differs")
                        model=_model(config["model"]); model.load_state_dict(ck["model"]); model.eval()
                    pred=streaming_infer(im,model,classes=3,roi_size=tuple(train_policy["patch_size"]),
                                         mean=train_policy["mean"],std=train_policy["std"],device=device,max_host_bytes=max_host_bytes)
                    _publish_prediction(pack,pred,row)
                rows.append({"case":a.id,"group":a.group,"counts":_counts(pred,ref),
                             "receipt_sha256":digest(pack/"receipt.json")})
            del model
            results.append({"epoch":ep,"checkpoint_sha256":cp_sha,"patch_validation_loss":history[ep-1]["validation_loss"],
                            **_aggregate(rows),"cases":rows})
        selected=max(results,key=lambda a:(a["min_class_mean_dice"],a["macro_dice"],-a["epoch"]))
        receipt={"state":"VALIDATION_SELECTED_NOT_HELD_OUT_QUALIFIED","contract_sha256":digest(root/"contract.json"),
                 "selected_epoch":selected["epoch"],"patch_best_epoch":patch_best,"selected_checkpoint_sha256":selected["checkpoint_sha256"],
                 "candidates":results,"scope":"whole derived validation volumes; not original CTA or held-out accuracy"}
        path=root/"selection.json"; model_path=root/"model.pt"
        if path.exists():
            saved=json.loads(path.read_text())
            if not model_path.is_file() or model_path.is_symlink() or saved!={**receipt,"model_sha256":digest(model_path)}:
                raise ValueError("frozen selection receipt or model differs")
            return saved
        if verify_only or model_path.exists() or model_path.is_symlink():
            raise ValueError("incomplete selected-model publication")
        ck=torch.load(epochs[selected["epoch"]-1]/"checkpoint.pt",map_location="cpu",weights_only=True)
        if ck["epoch"]!=selected["epoch"] or ck["contract_sha256"]!=tc_digest(contract):
            raise ValueError("selected checkpoint identity differs")
        model=_model(config["model"]); model.load_state_dict(ck["model"]); model.eval()
        with tempfile.TemporaryDirectory(prefix=".selected-",dir=root) as tmp:
            output=Path(tmp)/"model.pt"
            with torch.inference_mode(): traced=torch.jit.trace(model,torch.zeros(1,1,*train_policy["patch_size"]))
            with output.open("xb") as f: torch.jit.save(traced,f)
            os.rename(output,model_path)
        result={**receipt,"model_sha256":digest(model_path)}
        dump_json(path,result); return result
    finally:
        lock.unlink(missing_ok=True)

def tc_digest(contract):
    return contract["training_contract_sha256"]
