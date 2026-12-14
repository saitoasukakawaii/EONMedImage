"""Whitelisted local research inference. No network listener or uploads.

Torch full-volume slabs, ORT static patches, and native prompted models.
No references, automatic anatomical approval, or treatment recommendation.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ..exchange.bundle import digest
from ..io.volume import read_volume
from .contracts import fingerprint,ModelSpec
from .evidence import check_evidence,write_evidence

SCHEMA="eonmedimage.ai.local-inference.v1"


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _request(path):
    sha=digest(path); d=_read(path)
    if (not isinstance(d,dict) or set(d)!={"schema","image","image_sha256","backend","device","model","settings"}
            or d["schema"]!=SCHEMA or d["backend"] not in ("torch-slab","ort-static","native-prompt")
            or not isinstance(d["settings"],dict) or not isinstance(d["model"],dict)
            or not isinstance(d["device"],str) or not Path(d["image"]).is_absolute()
            or Path(d["image"]).is_symlink() or digest(d["image"])!=d["image_sha256"]):
        raise ValueError("explicit pinned local inference request required")
    image=read_volume(d["image"])
    if digest(path)!=sha or digest(d["image"])!=d["image_sha256"]:
        raise ValueError("request or image changed")
    return d,image,sha


def _torch(d,image):
    import torch
    from .dissection_ensemble import _model
    from .partial_training import DissectionNet
    from .slab_inference import infer
    training,model=_model(d["model"])
    p=d["settings"]
    if set(p)!={"roi_size","precision","overlap","batch_windows","slab_depth","scratch",
               "max_disk_bytes","max_host_bytes","max_windows"}:
        raise ValueError("explicit slab inference settings required")
    asset=Path(d["model"]["run"])/"model.pt"
    net=DissectionNet(training["policy"]["channels"])
    net.load_state_dict(torch.load(asset,map_location="cpu",weights_only=True),strict=True)
    if digest(asset)!=model.asset_sha256:
        raise ValueError("source checkpoint changed")
    pred,info=infer(image,net,classes=7,mean=training["policy"]["mean"],std=training["policy"]["std"],
                    device=d["device"],**p)
    if digest(asset)!=model.asset_sha256:
        raise ValueError("source checkpoint changed during inference")
    return pred,model,info


def _ort(d,image):
    import onnxruntime as ort
    from . import onnx_parity as op
    from . import trt_cache
    m=d["model"]; p=d["settings"]
    if set(m)!={"spec","parity","receipt_sha256"} or set(p)!={"cache","scratch"}:
        raise ValueError("explicit static ONNX parity and scratch policy required")
    policy,training,model,_=op._prepare(m["spec"])
    receipt=op.verify(m["spec"],m["parity"],m["receipt_sha256"])
    if not receipt["parity"]["passed"]:
        raise ValueError("ONNX numerical parity has not passed")
    wanted="cpu" if policy["provider"]=="cpu" else "cuda:"+str(policy["device_id"])
    if d["device"]!=wanted or image.shape!=tuple(policy["patch_size"]):
        raise ValueError("ORT request must match qualified static grid and device")
    providers=op._provider_policy(policy)
    needed={v[0] if isinstance(v,tuple) else v for v in providers}
    if not needed<=set(ort.get_available_providers()):
        raise RuntimeError("requested providers unavailable")
    scratch=Path(p["scratch"])
    if scratch.is_symlink() or not scratch.is_dir():
        raise ValueError("explicit existing scratch directory required")
    cache=p["cache"]
    with tempfile.TemporaryDirectory(prefix=".ort-local-",dir=scratch) as tmp:
        tmp=Path(tmp)
        if cache is not None:
            if set(cache)!={"root","receipt_sha256"} or policy["provider"]!="tensorrt":
                raise ValueError("explicit TensorRT cache required")
            r=trt_cache.verify(m["spec"],m["parity"],m["receipt_sha256"],cache["root"],cache["receipt_sha256"])
            local=tmp/"engines"; shutil.copytree(Path(cache["root"])/"engines",local)
            opts=dict(providers[0][1])
            opts.update(trt_engine_cache_enable="1",trt_engine_cache_path=str(local))
            providers[0]=(providers[0][0],opts)
        so=ort.SessionOptions()
        so.intra_op_num_threads=policy["threads"]; so.inter_op_num_threads=1
        so.enable_profiling=True; so.profile_file_prefix=str(tmp/"profile")
        if policy["provider"]!="cpu" and not policy["allow_cpu_nodes"]:
            so.add_session_config_entry("session.disable_cpu_ep_fallback","1")
        onnx=Path(m["parity"])/"model.onnx"
        session=ort.InferenceSession(str(onnx),sess_options=so,providers=providers)
        session.disable_fallback()
        if not needed<=set(session.get_providers()):
            raise RuntimeError("provider initialization fell back")
        x=((image.data.astype(np.float64)-training["policy"]["mean"])/training["policy"]["std"]).astype(np.float32)[None,None]
        if not np.isfinite(x).all():
            raise ValueError("nonfinite normalized patch")
        try:
            z=session.run(["logits"],{"image":x})[0]
        finally:
            profile=Path(session.end_profiling())
        counts=op._provider_counts(op._read(profile),policy)
        if (z.shape!=(1,7,*image.shape) or z.dtype!=np.float32 or not np.isfinite(z).all()
                or digest(onnx)!=receipt["assets"]["model.onnx"]):
            raise ValueError("invalid or changed static ONNX output")
        if cache is not None and trt_cache._inventory(local)!=r["engine_files"]:
            raise ValueError("cached engine files changed; new cache validation required")
    spec=ModelSpec("ort-static",model.model_id,model.revision,receipt["assets"]["model.onnx"],"CT_BODY",model.labels,())
    return image.with_data(z.argmax(1)[0].astype(np.uint32),"label"),spec,{"provider_node_events":counts,
                  "source_model":model.to_dict(),"parity_receipt_sha256":m["receipt_sha256"]}


def run(request,output):
    d,image,sha=_request(request)
    root=Path(output).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    if d["backend"]=="native-prompt":
        from . import foundation_native as fn
        if set(d["model"])!={"plan","sha256"} or d["settings"] or digest(d["model"]["plan"])!=d["model"]["sha256"]:
            raise ValueError("explicit frozen native prompt plan required")
        plan=_read(d["model"]["plan"])
        # Use a fresh local process for SAM through the CLI. The original
        # foundation evidence format remains intact for existing audits.
        fn.propose(image,plan,root,device=d["device"])
    else:
        pred,model,info=_torch(d,image) if d["backend"]=="torch-slab" else _ort(d,image)
        if digest(request)!=sha or digest(d["image"])!=d["image_sha256"]:
            raise ValueError("frozen request changed during inference")
        write_evidence(root,image,pred,model,device=d["device"],
                       configuration={"request_sha256":sha,"request":d},auxiliary=info)
    return check(request,root,digest(root/"manifest.json"))


def check(request,output,sha):
    d,image,request_sha=_request(request)
    root=Path(output)
    if root.is_symlink() or digest(root/"manifest.json")!=sha:
        raise ValueError("pinned evidence identity differs")
    report=check_evidence(root); run_doc=_read(root/"run.json")
    if (report["input_sha256"]!=fingerprint(image) or report["ground_truth_sha256"] is not None
            or run_doc.get("parent_evidence_sha256") is not None or (root/"review.json").exists()
            or run_doc["device_requested"]!=d["device"]):
        raise ValueError("candidate differs from original reference-free request")
    if d["backend"]=="native-prompt":
        from . import foundation_native as fn
        if digest(d["model"]["plan"])!=d["model"]["sha256"] or _read(root/"configuration.json")!=_read(d["model"]["plan"]):
            raise ValueError("native prompt plan differs")
        fn.check(root)
    else:
        if _read(root/"configuration.json")!={"request_sha256":request_sha,"request":d}:
            raise ValueError("inference request differs")
        if d["backend"]=="torch-slab":
            from .dissection_ensemble import _model
            _,expected=_model(d["model"])
        else:
            from . import onnx_parity as op
            m=d["model"]
            policy,_,model,_=op._prepare(m["spec"])
            receipt=op.verify(m["spec"],m["parity"],m["receipt_sha256"])
            if not receipt["parity"]["passed"]:
                raise ValueError("ONNX numerical parity has not passed")
            wanted="cpu" if policy["provider"]=="cpu" else "cuda:"+str(policy["device_id"])
            if d["device"]!=wanted or image.shape!=tuple(policy["patch_size"]):
                raise ValueError("ORT request device or grid differs")
            expected=ModelSpec("ort-static",model.model_id,model.revision,
                               receipt["assets"]["model.onnx"],"CT_BODY",model.labels,())
        if run_doc["model"]!=expected.to_dict():
            raise ValueError("recorded model identity differs from frozen request")
    return {"state":"UNREVIEWED_CANDIDATE","evidence_sha256":sha,
            "prediction_sha256":report["prediction_sha256"],"structural_gate_passed":report["passed"],
            "scope":"reference-free local prediction only; not anatomical or clinical approval"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("run"); a.add_argument("request"); a.add_argument("output")
    a=sub.add_parser("check"); a.add_argument("request"); a.add_argument("output"); a.add_argument("sha256")
    a=p.parse_args(argv)
    r=run(a.request,a.output) if a.command=="run" else check(a.request,a.output,a.sha256)
    print(json.dumps(r,allow_nan=False))
    return 0 if r["structural_gate_passed"] else 2


if __name__=="__main__":
    raise SystemExit(main())
