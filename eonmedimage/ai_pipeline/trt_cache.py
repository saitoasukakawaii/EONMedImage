"""Isolated ONNX Runtime TensorRT engine cache, bound to checked weights.

Actual CUDA/TensorRT execution is required. A second successful session
with unchanged cache bytes is not proof of an engine cache hit or speedup.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

from ..exchange.bundle import digest,dump_json
from . import onnx_parity as op

SCHEMA="eonmedimage.ai.trt-cache.v1"


def _runtime(device_id):
    import torch
    import onnxruntime as ort
    import tensorrt as trt
    if not torch.cuda.is_available() or device_id>=torch.cuda.device_count():
        raise RuntimeError("actual CUDA device required")
    p=torch.cuda.get_device_properties(device_id)
    uuid=str(getattr(p,"uuid",""))
    if not uuid or uuid=="None":
        raise RuntimeError("runtime must expose device UUID for cache binding")
    return {"ort":ort.__version__,"tensorrt":trt.__version__,"torch":str(torch.__version__),
            "cuda_build":torch.version.cuda,"device_uuid":uuid,"name":p.name,
            "capability":[p.major,p.minor],"memory_bytes":p.total_memory,
            "device_id":device_id}


def _inventory(root):
    root=Path(root)
    if root.is_symlink() or not root.is_dir() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("unsafe engine cache")
    files={p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    if not any(k.endswith(".engine") for k in files):
        raise ValueError("no actual serialized TensorRT engine found")
    return files


def _spec(spec,parity,sha):
    d,training,model,contract=op._prepare(spec)
    if d["provider"]!="tensorrt":
        raise ValueError("TensorRT parity specification required")
    r=op.verify(spec,parity,sha)
    if not r["parity"]["passed"]:
        raise ValueError("successful prior parity required")
    return d,training,{"parity_receipt_sha256":sha,"onnx_sha256":r["assets"]["model.onnx"],
                      "model":model.to_dict(),"parity_contract":contract}


def session_probes(d,training,onnx,engines,profile_prefix):
    import numpy as np
    import onnxruntime as ort
    providers=op._provider_policy(d)
    provider_options=dict(providers[0][1])
    provider_options.update(trt_engine_cache_enable="1",trt_engine_cache_path=str(engines))
    providers[0]=(providers[0][0],provider_options)
    required={p[0] if isinstance(p,tuple) else p for p in providers}
    if not required<=set(ort.get_available_providers()):
        raise RuntimeError("TensorRT/CUDA providers unavailable")
    so=ort.SessionOptions()
    so.intra_op_num_threads=d["threads"]; so.inter_op_num_threads=1
    so.enable_profiling=True; so.profile_file_prefix=str(profile_prefix)
    if not d["allow_cpu_nodes"]:
        so.add_session_config_entry("session.disable_cpu_ep_fallback","1")
    start=time.perf_counter()
    s=ort.InferenceSession(str(onnx),sess_options=so,providers=providers)
    s.disable_fallback()
    setup=time.perf_counter()-start
    if not required<=set(s.get_providers()):
        raise RuntimeError("provider initialization fell back")
    outputs={}; start=time.perf_counter()
    try:
        for name,entry in d["probes"].items():
            outputs[name]=s.run(["logits"],{"image":op._probe(entry,training)})[0]
    finally:
        profile=Path(s.end_profiling())
    elapsed=time.perf_counter()-start
    if profile.is_symlink() or not profile.resolve().is_relative_to(Path(profile_prefix).parent.resolve()):
        raise ValueError("invalid local profile")
    counts=op._provider_counts(op._read(profile),d)
    return outputs,{"setup_s":setup,"probe_execution_s":elapsed,"provider_node_events":counts}


def build(spec,parity,parity_sha,destination,*,max_cache_bytes):
    import numpy as np
    if type(max_cache_bytes) is not int or max_cache_bytes<1:
        raise ValueError("explicit positive cache disk budget required")
    d,training,contract=_spec(spec,parity,parity_sha)
    runtime=_runtime(d["device_id"])
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".trt-cache-",dir=root.parent) as tmp:
        tmp=Path(tmp); stage=tmp/"run"; stage.mkdir(); engines=stage/"engines"; engines.mkdir()
        onnx=Path(parity)/"model.onnx"
        a,first=session_probes(d,training,onnx,engines,tmp/"cold")
        files=_inventory(engines)
        if sum(p.stat().st_size for p in engines.rglob("*") if p.is_file())>max_cache_bytes:
            raise ValueError("engine cache exceeds disk budget")
        warm=tmp/"warm-engines"; shutil.copytree(engines,warm)
        b,second=session_probes(d,training,onnx,warm,tmp/"warm")
        unchanged=_inventory(warm)==files
        metrics={}
        for name in d["probes"]:
            eager=np.load(Path(parity)/"probes"/(name+"-eager.npy"),allow_pickle=False)
            metrics[name]={"first":op._metrics(eager,a[name],d),"second":op._metrics(eager,b[name],d),
                           "session_to_session":op._metrics(a[name],b[name],d)}
        passed=unchanged and all(m["passed"] for row in metrics.values() for m in row.values())
        result={"schema":SCHEMA+".receipt","contract":contract,"runtime":runtime,"engine_files":files,
                "first":first,"second":second,"unchanged_cache":unchanged,"metrics":metrics,"passed":passed,
                "implementation_sha256":digest(Path(__file__)),
                "scope":"local actual TensorRT engine build and repeat-session parity; cache hit/speedup and medical accuracy not proven"}
        if _spec(spec,parity,parity_sha)[2]!=contract or _runtime(d["device_id"])!=runtime:
            raise ValueError("cache source/runtime changed")
        dump_json(stage/"receipt.json",result)
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        os.rename(stage,root)
    return {"receipt_sha256":digest(root/"receipt.json"),**result}


def verify(spec,parity,parity_sha,root,sha,*,require_runtime=True):
    d,_,contract=_spec(spec,parity,parity_sha)
    root=Path(root)
    if root.is_symlink() or digest(root/"receipt.json")!=sha:
        raise ValueError("pinned cache receipt identity differs")
    r=op._read(root/"receipt.json")
    if (r["schema"]!=SCHEMA+".receipt" or r["contract"]!=contract
            or r["implementation_sha256"]!=digest(Path(__file__))
            or r["engine_files"]!=_inventory(root/"engines")
            or require_runtime and r["runtime"]!=_runtime(d["device_id"])):
        raise ValueError("engine cache identity/runtime differs")
    if r["passed"] is not True:
        raise ValueError("cache repeat-session parity did not pass")
    return r


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("parity"); p.add_argument("parity_sha"); p.add_argument("output")
    p.add_argument("--max-cache-bytes",type=int,required=True)
    a=p.parse_args(argv)
    r=build(a.spec,a.parity,a.parity_sha,a.output,max_cache_bytes=a.max_cache_bytes)
    print(json.dumps(r,allow_nan=False))
    return 0 if r["passed"] else 2


if __name__=="__main__":
    raise SystemExit(main())
