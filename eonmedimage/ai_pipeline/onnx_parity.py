"""Static ONNX patch export with actual execution-provider and numerical checks.

Only trusted verified DissectionNet exports and explicit local intensity
probes. No reference labels, download, TensorRT fallback claim or clinical
validation. Keep raw logits and receipts local.
"""
import argparse
from collections import Counter
import inspect
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume
from .contracts import fingerprint
from .dissection_ensemble import _model

SCHEMA="eonmedimage.ai.onnx-parity.v1"
PROVIDERS={"cpu":"CPUExecutionProvider","cuda":"CUDAExecutionProvider","tensorrt":"TensorrtExecutionProvider"}


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _prepare(spec):
    sha=digest(spec); d=_read(spec)
    fields={"schema","model","patch_size","opset","provider","device_id","allow_cpu_nodes",
            "trt_fp16","threads","probes","max_logit_bytes","atol","rtol","min_label_agreement"}
    if (set(d)!=fields or d["schema"]!=SCHEMA or d["provider"] not in PROVIDERS
            or type(d["device_id"]) is not int or d["device_id"]<0
            or type(d["threads"]) is not int or not 1<=d["threads"]<=128
            or type(d["opset"]) is not int or not 17<=d["opset"]<=20
            or type(d["allow_cpu_nodes"]) is not bool or type(d["trt_fp16"]) is not bool
            or d["trt_fp16"] and d["provider"]!="tensorrt"
            or d["provider"]=="cpu" and (d["device_id"]!=0 or d["allow_cpu_nodes"])
            or not isinstance(d["patch_size"],list) or len(d["patch_size"])!=3
            or any(type(n) is not int or n<2 for n in d["patch_size"])
            or math.prod(d["patch_size"])>2000000
            or type(d["max_logit_bytes"]) is not int or d["max_logit_bytes"]<1
            or any(type(d[k]) not in (int,float) or not math.isfinite(d[k]) or d[k]<0 for k in ("atol","rtol"))
            or type(d["min_label_agreement"]) not in (int,float) or not 0<d["min_label_agreement"]<=1
            or not isinstance(d["probes"],dict) or not 1<=len(d["probes"])<=32):
        raise ValueError("explicit bounded ONNX parity policy required")
    if 2*4*7*math.prod(d["patch_size"])*len(d["probes"])>d["max_logit_bytes"]:
        raise ValueError("raw logit disk budget exceeded")
    r,model=_model(d["model"])
    inputs={}
    for name,entry in d["probes"].items():
        if (not isinstance(name,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,48}",name)
                or set(entry)!={"path","sha256"} or digest(entry["path"])!=entry["sha256"]):
            raise ValueError("explicit probe identity required")
        image=read_volume(entry["path"])
        if image.kind!="intensity" or image.shape!=tuple(d["patch_size"]):
            raise ValueError("probe must have exact static patch shape")
        inputs[name]=fingerprint(image)
    if digest(spec)!=sha:
        raise ValueError("parity spec changed")
    return d,r,model,{"spec_sha256":sha,"model_receipt_sha256":d["model"]["receipt_sha256"],
                       "model":model.to_dict(),"probe_fingerprints":inputs,
                       "implementation_sha256":digest(Path(__file__))}


def _provider_policy(d):
    name=PROVIDERS[d["provider"]]
    if d["provider"]=="cpu":
        return [name]
    cuda=("CUDAExecutionProvider",{"device_id":str(d["device_id"])})
    providers=[cuda] if d["provider"]=="cuda" else [
        (name,{"device_id":str(d["device_id"]),"trt_fp16_enable":str(int(d["trt_fp16"])),
               "trt_engine_cache_enable":"0"}),cuda]
    if d["allow_cpu_nodes"]:
        providers.append("CPUExecutionProvider")
    return providers


def _provider_counts(trace,d):
    if not isinstance(trace,list):
        raise ValueError("invalid ORT profile")
    counts=Counter(event.get("args",{}).get("provider") for event in trace
                   if event.get("cat")=="Node" and event.get("args",{}).get("provider"))
    permitted={v[0] if isinstance(v,tuple) else v for v in _provider_policy(d)}
    primary=PROVIDERS[d["provider"]]
    # A registered provider alone is not proof of execution.
    if not counts or primary not in counts or set(counts)-permitted:
        raise ValueError("requested execution provider did not execute or unapproved fallback executed")
    return dict(sorted(counts.items()))


def _metrics(a,b,d):
    shape=(1,7,*d["patch_size"])
    if (a.shape!=shape or b.shape!=shape or a.dtype!=np.float32 or b.dtype!=np.float32
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("finite static FP32 logits required")
    err=np.abs(a.astype(np.float64)-b.astype(np.float64))
    agreement=float(np.mean(a.argmax(1)==b.argmax(1)))
    close=bool(np.all(err<=d["atol"]+d["rtol"]*np.abs(a.astype(np.float64))))
    return {"max_abs_error":float(err.max()),"mean_abs_error":float(err.mean()),
            "label_agreement":agreement,"logit_gate":close,
            "passed":close and agreement>=d["min_label_agreement"]}


def _onnx_check(path,shape,opset):
    import onnx
    model=onnx.load(str(path),load_external_data=False)
    if any(t.data_location==onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError("external ONNX tensor assets not supported")
    onnx.checker.check_model(model,full_check=True)
    if not any(x.domain in ("","ai.onnx") and x.version==opset for x in model.opset_import):
        raise ValueError("ONNX opset differs")
    def dims(x):
        return [q.dim_value for q in x.type.tensor_type.shape.dim]
    if (len(model.graph.input)!=1 or len(model.graph.output)!=1
            or model.graph.input[0].name!="image" or model.graph.output[0].name!="logits"
            or dims(model.graph.input[0])!=[1,1,*shape] or dims(model.graph.output[0])!=[1,7,*shape]):
        raise ValueError("ONNX static ABI differs")


def _probe(entry,training):
    im=read_volume(entry["path"])
    if digest(entry["path"])!=entry["sha256"]:
        raise ValueError("probe changed")
    p=training["policy"]
    x=((im.data.astype(np.float64)-p["mean"])/p["std"]).astype(np.float32)[None,None]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite normalized probe")
    return x


def _assets(root,names):
    expected={"model.onnx","profile.json"}
    for name in names:
        expected|={f"probes/{name}-eager.npy",f"probes/{name}-ort.npy"}
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("unsafe parity artifact path")
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}-{"receipt.json"}
    if actual!=expected:
        raise ValueError("unexpected parity artifact set")
    return {k:digest(root/k) for k in sorted(expected)}


def _score(root,d):
    counts=_provider_counts(_read(root/"profile.json"),d)
    rows={}
    for name in d["probes"]:
        a=np.load(root/"probes"/(name+"-eager.npy"),allow_pickle=False)
        b=np.load(root/"probes"/(name+"-ort.npy"),allow_pickle=False)
        rows[name]=_metrics(a,b,d)
    return {"provider_node_events":counts,"probes":rows,"passed":all(r["passed"] for r in rows.values())}


def run(spec,destination):
    import torch
    import onnx
    import onnxruntime as ort
    from .partial_training import DissectionNet
    d,training,model,contract=_prepare(spec)
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    checkpoint=Path(d["model"]["run"])/"model.pt"
    net=DissectionNet(training["policy"]["channels"])
    net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    if digest(checkpoint)!=model.asset_sha256:
        raise ValueError("model weights changed")
    net.eval()
    providers=_provider_policy(d)
    required={p[0] if isinstance(p,tuple) else p for p in providers}
    if not required<=set(ort.get_available_providers()):
        raise RuntimeError("requested ORT providers unavailable")
    root.parent.mkdir(parents=True,exist_ok=True)
    old_threads=torch.get_num_threads()
    try:
        torch.set_num_threads(d["threads"])
        with tempfile.TemporaryDirectory(prefix=".onnx-parity-",dir=root.parent) as tmp:
            stage=Path(tmp)/"run"; stage.mkdir(); (stage/"probes").mkdir()
            path=stage/"model.onnx"
            # Pin legacy static exporter explicitly across supported torch
            # versions; no dynamic shapes or external weight shards.
            kwargs={"input_names":["image"],"output_names":["logits"],"opset_version":d["opset"]}
            sig=inspect.signature(torch.onnx.export).parameters
            if "dynamo" in sig:
                kwargs["dynamo"]=False
            if "external_data" in sig:
                kwargs["external_data"]=False
            with torch.no_grad():
                torch.onnx.export(net,torch.zeros(1,1,*d["patch_size"]),str(path),**kwargs)
            _onnx_check(path,d["patch_size"],d["opset"])
            so=ort.SessionOptions()
            so.intra_op_num_threads=d["threads"]; so.inter_op_num_threads=1
            so.enable_profiling=True
            so.profile_file_prefix=str(Path(tmp)/"profile")
            if d["provider"]!="cpu" and not d["allow_cpu_nodes"]:
                so.add_session_config_entry("session.disable_cpu_ep_fallback","1")
            session=ort.InferenceSession(str(path),sess_options=so,providers=providers)
            session.disable_fallback()
            if not required<=set(session.get_providers()):
                raise RuntimeError("ORT provider initialization fell back")
            try:
                for name,entry in d["probes"].items():
                    x=_probe(entry,training)
                    with torch.inference_mode():
                        a=net(torch.from_numpy(x)).float().numpy()
                    b=session.run(["logits"],{"image":x})[0]
                    _metrics(a,b,d)
                    np.save(stage/"probes"/(name+"-eager.npy"),a,allow_pickle=False)
                    np.save(stage/"probes"/(name+"-ort.npy"),b,allow_pickle=False)
            finally:
                profile=Path(session.end_profiling())
            if not profile.is_file() or not profile.resolve().is_relative_to(Path(tmp).resolve()):
                raise ValueError("missing local ORT execution profile")
            trace=_read(profile)
            # Preserve only the actual provider-event records needed for
            # independent counting; no arbitrary runtime paths.
            dump_json(stage/"profile.json",[{"cat":"Node","args":{"provider":e["args"]["provider"]}}
                for e in trace if e.get("cat")=="Node" and e.get("args",{}).get("provider")])
            result={"schema":SCHEMA+".receipt","contract":contract,
                    "runtime":{"torch":str(torch.__version__),"onnx":onnx.__version__,"ort":ort.__version__,
                               "registered_providers":session.get_providers()},
                    "assets":_assets(stage,d["probes"]),"parity":_score(stage,d),
                    "scope":"static patch numerical parity on supplied probes, not full-volume, performance or clinical qualification"}
            if _prepare(spec)[3]!=contract or digest(checkpoint)!=model.asset_sha256:
                raise ValueError("frozen inputs changed")
            dump_json(stage/"receipt.json",result)
            if root.exists() or root.is_symlink():
                raise FileExistsError(root)
            os.rename(stage,root)
    finally:
        torch.set_num_threads(old_threads)
    return {"receipt_sha256":digest(root/"receipt.json"),**result}


def verify(spec,root,sha):
    d,_,_,contract=_prepare(spec)
    root=Path(root)
    if root.is_symlink() or digest(root/"receipt.json")!=sha:
        raise ValueError("pinned parity receipt identity differs")
    r=_read(root/"receipt.json")
    if (r["schema"]!=SCHEMA+".receipt" or r["contract"]!=contract
            or r["assets"]!=_assets(root,d["probes"])):
        raise ValueError("parity assets or contract differ")
    _onnx_check(root/"model.onnx",d["patch_size"],d["opset"])
    if r["parity"]!=_score(root,d):
        raise ValueError("raw logits or execution-provider metrics differ")
    return {"receipt_sha256":sha,**r}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("run"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("verify"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("sha256")
    a=p.parse_args(argv)
    r=run(a.spec,a.output) if a.command=="run" else verify(a.spec,a.output,a.sha256)
    print(json.dumps(r,allow_nan=False))
    return 0 if r["parity"]["passed"] else 2


if __name__=="__main__":
    raise SystemExit(main())
