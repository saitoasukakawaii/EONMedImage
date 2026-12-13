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

def _load_reviewed(evidence_dir):
    import json
    from pathlib import Path
    from .evidence import check_evidence
    from .contracts import ModelSpec
    from ..io.volume import read_volume
    from ..exchange.bundle import digest
    root=Path(evidence_dir)
    check_evidence(root)
    if not (root/"review.json").is_file(): raise ValueError("review receipt missing")
    read=lambda name:json.loads((root/name).read_text(encoding="utf-8"))
    spec=ModelSpec(**read("run.json")["model"])
    src=read_volume(root/"input.npz"); pred=read_volume(root/"prediction.npz","label")
    gt=read_volume(root/"ground_truth.npz","label") if (root/"ground_truth.npz").exists() else None
    return src,pred,spec,read("review.json"),gt,digest(root/"manifest.json")

def _publish_handoff(destination,build,receipt):
    """Stage derived bundle and preserve the evidence binding outside its manifest."""
    import os
    from pathlib import Path
    import tempfile
    from ..exchange.bundle import dump_json,digest
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eon-ai-handoff-",dir=dest.parent) as d:
        stage=Path(d)/"handoff"
        stage.mkdir()
        built=build(Path(d),stage/"case")
        if built!=stage/"case" or not built.is_dir():
            raise ValueError("invalid downstream publication")
        # Record artifact digests outside the immutable downstream bundle.
        receipt["downstream_files"]={p.relative_to(built).as_posix():digest(p)
                                      for p in sorted(built.rglob("*")) if p.is_file()}
        dump_json(stage/"ai_handoff.json",receipt)
        if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
        os.rename(stage,dest)
    return dest

def prepare_reviewed_fsi(evidence_dir,mapping,physics_spec,destination,*,allow_disconnected_false_lumen=False):
    """Handoff through existing verified dissection and EONMesh/FSI contracts."""
    from ..exchange.dissection import export_dissection
    from ..exchange.fsi_workflow import prepare_fsi
    src,pred,spec,receipt,gt,manifest_hash=_load_reviewed(evidence_dir)
    anatomy=dissection_candidate(src,pred,spec,receipt,mapping,ground_truth=gt,allow_disconnected_false_lumen=allow_disconnected_false_lumen)
    def build(work,case):
        bundle=export_dissection(work/"anatomy",anatomy)
        return prepare_fsi(bundle,physics_spec,case)
    return _publish_handoff(destination,build,{"schema":"eonmedimage.ai.handoff.v1",
        "source_manifest_sha256":manifest_hash,"prediction_sha256":receipt["prediction_sha256"],
        "model":spec.to_dict(),"mapping":mapping,"scope":"PREPARED_NOT_SOLVED",
        "allow_disconnected_false_lumen":allow_disconnected_false_lumen})

def prepare_reviewed_cfd(evidence_dir,mapping,geometry_spec,destination,*,connections=()):
    """Use reviewed vessel union and explicit physical cuts/ports for CFD meshing."""
    from ..reconstruction import mask_to_surface,clip_plane
    from ..exchange.bundle import export_bundle
    src,pred,spec,receipt,gt,manifest_hash=_load_reviewed(evidence_dir)
    connections=tuple(tuple(edge) for edge in connections)
    mask=aorta_candidate(src,pred,spec,receipt,mapping,connections=connections,ground_truth=gt)
    if set(geometry_spec)-{"cuts","ports","tolerance_mm","max_volume_mm3","wall_thickness_mm","wall_layers","include_vtp"}:
        raise ValueError("unknown geometry specification")
    def build(work,case):
        surface=mask_to_surface(mask)
        for plane in geometry_spec["cuts"]:
            surface=clip_plane(surface,plane["origin_mm"],plane["keep_normal"])
        options={k:v for k,v in geometry_spec.items() if k not in ("cuts","ports")}
        return export_bundle(case,surface,geometry_spec["ports"],provenance=["marching_cubes","plane_clip"],**options)
    return _publish_handoff(destination,build,{"schema":"eonmedimage.ai.handoff.v1",
        "source_manifest_sha256":manifest_hash,"prediction_sha256":receipt["prediction_sha256"],
        "model":spec.to_dict(),"mapping":mapping,"connections":connections,
        "scope":"GEOMETRY_PREPARED_NOT_MESHED_OR_SOLVED"})
