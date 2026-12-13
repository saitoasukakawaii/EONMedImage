"""Compare actual local backends on a common, explicitly mapped endpoint."""
import json
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from .contracts import ModelSpec,fingerprint
from .adapters import default_registry
from .dataset import load_manifest
from .evidence import write_evidence,check_evidence
from ..io.volume import read_volume
from ..validation import segmentation_metrics

def compare_aorta(manifest,model_config,destination,*,prediction_ids,reference_ids,
                  device="cpu",min_dice,min_cases=1,reuse=False,registry=None):
    """Assess binary union agreement, never claim TL/FL classification.

    Use independent references of the same anatomical extent if possible.
    The Graz TL/FL union excludes clearly thrombosed regions, and is not
    generally equivalent to a foundation model's whole-aorta target.
    No label-derived cropping or inference prompts are applied to test images.
    """
    pred_ids,ref_ids=tuple(prediction_ids),tuple(reference_ids)
    for seq in (pred_ids,ref_ids):
        if not seq or len(set(seq))!=len(seq) or any(type(i)is not int or i<=0 for i in seq):
            raise ValueError("explicit unique positive endpoint label IDs required")
    if not np.isfinite(min_dice) or not 0<=min_dice<=1 or type(min_cases)is not int or min_cases<1:
        raise ValueError("explicit qualification thresholds required")
    doc=json.loads(Path(model_config).read_text())
    if set(doc)-{"model","config"}: raise ValueError("unexpected model config fields")
    spec=ModelSpec(**doc["model"]); config=doc.get("config",{})
    if not set(pred_ids)<=set(spec.labels) or not isinstance(config,dict): raise ValueError("unknown predicted label")
    cases=[c for c in load_manifest(manifest,verify=False) if c.split=="test"]
    if len(cases)<min_cases: raise ValueError("insufficient held-out cases")
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.aorta-comparison.v1","dataset_sha256":digest(manifest),
              "model_config_sha256":digest(model_config),"prediction_ids":list(pred_ids),
              "reference_ids":list(ref_ids),"device":device,"min_dice":min_dice,"min_cases":min_cases}
    if root.is_symlink(): raise ValueError("unsafe destination")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("use a new destination for changed contract")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    reg=registry or default_registry(); results=[]
    for case in cases:
        try:
            image,ref=case.load()
            expected=ref.with_data(np.isin(ref.data,ref_ids),"mask")
            if not expected.data.any(): raise ValueError("reference endpoint absent")
            pack=root/case.id
            reused=pack.exists()
            if not reused:
                raw=reg.run(image,spec,device=device,**config)
                write_evidence(pack,image,raw,spec,device=device,configuration=config)
            report=check_evidence(pack)
            run=json.loads((pack/"run.json").read_text())
            saved=json.loads((pack/"configuration.json").read_text())
            if (not report["passed"] or report["input_sha256"]!=fingerprint(image)
                or report["ground_truth_sha256"] is not None or run["model"]!=spec.to_dict()
                or run["device_requested"]!=device or saved!=config or (pack/"review.json").exists()):
                raise ValueError("raw model evidence differs from endpoint contract")
            raw=read_volume(pack/"prediction.npz","label")
            actual=raw.with_data(np.isin(raw.data,pred_ids),"mask")
            if actual.data.any():
                metrics=segmentation_metrics(actual,expected)
            else:
                metrics={"dice":0.,"iou":0.,"hd95_mm":None,"assd_mm":None,"volume_relative_error":-1.}
            results.append({"case":case.id,"passed":metrics["dice"]>=min_dice and bool(actual.data.any()),
                            "metrics":metrics,"raw_evidence_sha256":digest(pack/"manifest.json"),
                            "reference_sha256":case.reference_sha256,"reused":reused})
        except Exception as exc:
            results.append({"case":case.id,"passed":False,"error_type":type(exc).__name__})
    scores=[r["metrics"]["dice"] for r in results if "metrics" in r]
    result={"contract":contract,"model":spec.to_dict(),"cases":results,
            "mean_dice":float(np.mean(scores)) if scores else None,
            "passed":all(r["passed"] for r in results),
            "scope":"mapped binary endpoint agreement only; no branch/TL/FL accuracy or clinical claims"}
    temp=root/".summary.tmp"
    if temp.is_symlink(): raise ValueError("unsafe summary")
    dump_json(temp,result); temp.replace(root/"summary.json")
    return result
