"""Local immutable-style evidence packages (checksums, not signatures)."""
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
from importlib.metadata import version, PackageNotFoundError
from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume,write_volume
from .contracts import ModelSpec
from .quality import audit,require_review

def _versions():
    out={"python":platform.python_version()}
    for name in ("eonmedimage","numpy","scipy","torch","monai","nnunetv2","TotalSegmentator","SimpleITK"):
        try: out[name]=version(name)
        except PackageNotFoundError: pass
    return out

def write_evidence(directory,reference,prediction,spec,*,ground_truth=None,min_dice=None,max_components=None,receipt=None,device="cpu",configuration=None,parent_evidence_sha256=None,edit_record=None,auxiliary=None):
    """Store local research arrays, report and model contract; never upload."""
    root=Path(directory).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".eon-ai-",dir=root.parent))
    try:
        report=audit(reference,prediction,spec,ground_truth=ground_truth,min_dice=min_dice,max_components=max_components)
        write_volume(reference,stage/"input.npz")
        write_volume(prediction,stage/"prediction.npz")
        if ground_truth is not None: write_volume(ground_truth,stage/"ground_truth.npz")
        if receipt is not None:
            if require_review(reference,prediction,spec,receipt,ground_truth=ground_truth)!=report:
                raise ValueError("review policy differs from evidence policy")
            dump_json(stage/"review.json",receipt)
        dump_json(stage/"report.json",report)
        if configuration is not None:
            if not isinstance(configuration,dict): raise ValueError("model configuration must be a JSON object")
            dump_json(stage/"configuration.json",configuration)
        if auxiliary is not None:
            if not isinstance(auxiliary,dict): raise ValueError("auxiliary evidence must be a JSON object")
            dump_json(stage/"auxiliary.json",auxiliary)
        if edit_record is not None:
            if receipt is None or not parent_evidence_sha256 or edit_record.get("after")!=report["prediction_sha256"]:
                raise ValueError("edit record must bind reviewed output and parent evidence")
            dump_json(stage/"edit.json",edit_record)
        dump_json(stage/"run.json",{"schema":"eonmedimage.ai.run.v1","model":spec.to_dict(),"device_requested":device,
            "versions":_versions(),"parent_evidence_sha256":parent_evidence_sha256,"scope":"local research; no claim of clinical validation or complete environment lock"})
        dump_json(stage/"manifest.json",{"schema":"eonmedimage.ai.evidence.v1","files":{p.name:digest(p) for p in stage.iterdir()}})
        check_evidence(stage)
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root

def check_evidence(directory):
    """Recompute metrics from raw volumes, not from backend output JSON."""
    root=Path(directory)
    if root.is_symlink() or any(p.is_symlink() or not p.is_file() for p in root.iterdir()):
        raise ValueError("invalid evidence directory")
    def read(name):
        return json.loads((root/name).read_text(encoding="utf-8"))
    manifest=read("manifest.json")
    required={"input.npz","prediction.npz","report.json","run.json"}
    optional={"ground_truth.npz","review.json","configuration.json","edit.json","auxiliary.json"}
    files=manifest["files"]
    if manifest.get("schema")!="eonmedimage.ai.evidence.v1" or not required<=set(files)<=required|optional or set(files)!={p.name for p in root.iterdir()}-{"manifest.json"}:
        raise ValueError("evidence file set mismatch")
    if any(digest(root/k)!=v for k,v in files.items()): raise ValueError("evidence checksum mismatch")
    run=read("run.json")
    if run.get("schema")!="eonmedimage.ai.run.v1": raise ValueError("invalid run schema")
    spec=ModelSpec(**run["model"])
    src,pred=read_volume(root/"input.npz"),read_volume(root/"prediction.npz","label")
    gt=read_volume(root/"ground_truth.npz","label") if "ground_truth.npz" in files else None
    stored=read("report.json"); policy=stored["policy"]
    actual=audit(src,pred,spec,ground_truth=gt,min_dice=policy["min_dice"],max_components={int(k):v for k,v in policy["max_components"].items()})
    if stored!=actual: raise ValueError("independently recomputed report differs")
    if "edit.json" in files:
        edit=read("edit.json")
        if "review.json" not in files or not run.get("parent_evidence_sha256") or edit.get("after")!=actual["prediction_sha256"]:
            raise ValueError("edit evidence binding mismatch")
    if "review.json" in files and require_review(src,pred,spec,read("review.json"),ground_truth=gt)!=actual:
        raise ValueError("evidence review mismatch")
    return actual


def review_existing(directory,corrected,destination,*,approved):
    """Bind an operator-reviewed correction to the original inference evidence.

    The original pack is immutable. A second pack records the original
    evidence-manifest hash and counts of each old-to-new label transition.
    """
    import numpy as np
    from .contracts import aligned,fingerprint
    from .quality import review
    root=Path(directory)
    previous=check_evidence(root)
    run=json.loads((root/"run.json").read_text(encoding="utf-8"))
    spec=ModelSpec(**run["model"])
    src=read_volume(root/"input.npz")
    before=read_volume(root/"prediction.npz","label")
    after=aligned(src,corrected)
    gt=read_volume(root/"ground_truth.npz","label") if (root/"ground_truth.npz").exists() else None
    policy=previous["policy"]
    limits={int(k):v for k,v in policy["max_components"].items()}
    receipt=review(src,after,spec,approved=approved,ground_truth=gt,min_dice=policy["min_dice"],max_components=limits)
    changed=before.data!=after.data
    transitions=[]
    if changed.any():
        pairs,counts=np.unique(np.column_stack((before.data[changed],after.data[changed])),axis=0,return_counts=True)
        transitions=[{"from":int(a),"to":int(b),"voxels":int(n)} for (a,b),n in zip(pairs,counts)]
    cfg=json.loads((root/"configuration.json").read_text(encoding="utf-8")) if (root/"configuration.json").exists() else None
    return write_evidence(destination,src,after,spec,ground_truth=gt,min_dice=policy["min_dice"],max_components=limits,
        receipt=receipt,device=run["device_requested"],configuration=cfg,parent_evidence_sha256=digest(root/"manifest.json"),
        edit_record={"before":fingerprint(before),"after":fingerprint(after),"transitions":transitions,"changed_voxels":int(changed.sum())})
