"""Reviewed labels to vascular anatomy; semantic names are never inferred."""
from scipy import ndimage as ndi
import numpy as np
from .quality import require_review

def _masks(prediction,mapping):
    if not isinstance(mapping,dict) or not mapping or any(not isinstance(k,str) or not k or type(v)is not int or v<=0 for k,v in mapping.items()) or len(set(mapping.values()))!=len(mapping):
        raise ValueError("explicit unique anatomy-to-label map required")
    masks={k:prediction.with_data(prediction.data==v,"mask") for k,v in mapping.items()}
    if any(not v.data.any() for v in masks.values()):
        raise ValueError("mapped anatomy absent")
    return masks

def aorta_candidate(reference,prediction,spec,receipt,mapping,*,connections=(),ground_truth=None):
    require_review(reference,prediction,spec,receipt,ground_truth=ground_truth)
    masks=_masks(prediction,mapping)
    if "aorta" not in masks: raise ValueError("explicit aorta label required")
    s=ndi.generate_binary_structure(3,1)
    for name,mask in masks.items():
        if ndi.label(mask.data,s)[1]!=1: raise ValueError("disconnected reviewed vessel: "+name)
    for a,b in connections:
        if a==b or a not in masks or b not in masks or not np.any(ndi.binary_dilation(masks[a].data,s)&masks[b].data):
            raise ValueError("missing specified branch connection")
    union=np.logical_or.reduce([m.data for m in masks.values()])
    if ndi.label(union,s)[1]!=1: raise ValueError("vascular union disconnected")
    return prediction.with_data(union,"mask")

def dissection_candidate(reference,prediction,spec,receipt,mapping,*,ground_truth=None,allow_disconnected_false_lumen=False):
    from ..vascular.dissection import Dissection,Tear
    require_review(reference,prediction,spec,receipt,ground_truth=ground_truth)
    required={"true_lumen","false_lumen","flap"}
    if not required<=set(mapping) or any(k not in required|{"wall","thrombus"} and not k.startswith("tear:") for k in mapping):
        raise ValueError("explicit lumen/flap and optional wall/thrombus/tear labels required")
    masks=_masks(prediction,mapping)
    tears=tuple(Tear(k[5:],m) for k,m in sorted(masks.items()) if k.startswith("tear:"))
    return Dissection(masks["true_lumen"],masks["false_lumen"],masks["flap"],tears,
                      wall=masks.get("wall"),thrombus=masks.get("thrombus"),
                      allow_disconnected_false_lumen=allow_disconnected_false_lumen)

def prepare_reviewed_fsi(evidence_dir,mapping,physics_spec,destination,*,allow_disconnected_false_lumen=False):
    """Handoff through existing verified dissection and EONMesh/FSI contracts."""
    import json
    import tempfile
    from pathlib import Path
    from .evidence import check_evidence
    from .contracts import ModelSpec
    from ..io.volume import read_volume
    from ..exchange.dissection import export_dissection
    from ..exchange.fsi_workflow import prepare_fsi
    root=Path(evidence_dir)
    check_evidence(root)
    if not (root/"review.json").is_file(): raise ValueError("review receipt missing")
    read=lambda name:json.loads((root/name).read_text(encoding="utf-8"))
    spec=ModelSpec(**read("run.json")["model"])
    src=read_volume(root/"input.npz"); pred=read_volume(root/"prediction.npz","label")
    gt=read_volume(root/"ground_truth.npz","label") if (root/"ground_truth.npz").exists() else None
    anatomy=dissection_candidate(src,pred,spec,read("review.json"),mapping,ground_truth=gt,allow_disconnected_false_lumen=allow_disconnected_false_lumen)
    with tempfile.TemporaryDirectory(prefix="eon-ai-handoff-") as d:
        bundle=export_dissection(Path(d)/"anatomy",anatomy)
        return prepare_fsi(bundle,physics_spec,destination)
