"""Isolated runtime probe and actual model smoke qualification.

All outputs remain local. A tensor smoke pass is not a trained-model or
clinical validation. Model configurations must be operator-provisioned.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from ..exchange.bundle import digest,dump_json
from .contracts import ModelSpec,normalize_device,fingerprint
from .adapters import default_registry
from .evidence import write_evidence,check_evidence

_PROBE=r'''
import importlib, importlib.metadata as md, json, sys, torch
device=sys.argv[1]
packages=json.loads(sys.argv[2])
versions={}
for name in packages:
    importlib.import_module(name)
    try: versions[name]=md.version(name)
    except md.PackageNotFoundError: versions[name]="imported"
if device.startswith("cuda:"):
    i=int(device.split(":")[1])
    if not torch.cuda.is_available() or i>=torch.cuda.device_count():
        raise RuntimeError("requested CUDA unavailable")
    prop=torch.cuda.get_device_properties(i)
    hardware={"name":prop.name,"capability":[prop.major,prop.minor],"memory_bytes":prop.total_memory}
else:
    hardware={"name":"CPU"}
x=torch.arange(27,dtype=torch.float32,device=device).reshape(1,1,3,3,3).requires_grad_()
w=torch.ones((1,1,3,3,3),device=device,requires_grad=True)
y=torch.nn.functional.conv3d(x,w)
y.sum().backward()
if device.startswith("cuda:"): torch.cuda.synchronize(i)
if float(y.detach().cpu().item())!=351. or float(x.grad.sum().cpu())!=27. or float(w.grad.sum().cpu())!=351.:
    raise RuntimeError("tensor smoke mismatch")
print(json.dumps({"python":sys.version.split()[0],"torch":torch.__version__,
    "cuda_build":torch.version.cuda,"device":device,"hardware":hardware,"packages":versions,
    "convolution":351.,"gradient_sum":27.}))
'''

def probe_runtime(python,device,*,packages=(),timeout_s=120):
    exe=Path(python).absolute()
    device=normalize_device(device)
    allowed={"monai","nnunetv2","totalsegmentator","SimpleITK","numpy"}
    packages=list(packages)
    if not exe.is_file() or type(timeout_s)is not int or not 1<=timeout_s<=600 or len(set(packages))!=len(packages) or not set(packages)<=allowed:
        raise ValueError("explicit installed Python and supported package names required")
    env=os.environ.copy()
    env.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONNOUSERSITE":"1"})
    p=subprocess.run([str(exe),"-c",_PROBE,device,json.dumps(packages)],env=env,capture_output=True,text=True,timeout=timeout_s,check=False)
    if p.returncode: raise RuntimeError("isolated tensor runtime probe failed")
    try: result=json.loads(p.stdout.splitlines()[-1])
    except (IndexError,ValueError): raise RuntimeError("invalid runtime receipt") from None
    if result.get("device")!=device or result.get("convolution")!=351. or result.get("gradient_sum")!=27.:
        raise ValueError("runtime receipt mismatch")
    return {**result,"interpreter_sha256":digest(exe),"scope":"tensor forward/backward only"}

def qualify_model(image,model_config,destination,*,device="cuda:0",ground_truth=None,min_dice=None,registry=None):
    """Run actual configured backend; keep runtime identity and independent metrics."""
    import sys
    doc=json.loads(Path(model_config).read_text(encoding="utf-8"))
    if set(doc)-{"model","config"}: raise ValueError("unknown model fields")
    spec=ModelSpec(**doc["model"]); cfg=doc.get("config",{})
    device=normalize_device(device)
    if not isinstance(cfg,dict): raise ValueError("model config must be object")
    backend_packages={"monai":["monai"],"nnunet":["nnunetv2"],"totalsegmentator":["totalsegmentator"],
                      "nv-segment-ct":[],"nv-segment-ctmr":["monai"]}
    if spec.backend not in backend_packages: raise ValueError("unsupported production backend")
    python=cfg.get("python",sys.executable) if spec.backend.startswith("nv-") else sys.executable
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.mkdir(parents=True)
    try:
        runtime=probe_runtime(python,device,packages=backend_packages[spec.backend])
        start=time.monotonic()
        pred=(registry or default_registry()).run(image,spec,device=device,**cfg)
        elapsed=time.monotonic()-start
        pack=write_evidence(root/"evidence",image,pred,spec,ground_truth=ground_truth,min_dice=min_dice,
                            device=device,configuration=cfg)
        r=check_evidence(pack)
        out={"state":"REFERENCE_GATE_PASSED" if r["passed"] and ground_truth is not None else
                     ("STRUCTURAL_GATE_PASSED" if r["passed"] else "FAILED"),
             "runtime":runtime,"elapsed_s":elapsed,"model":spec.to_dict(),
             "input_sha256":fingerprint(image),"evidence_sha256":digest(pack/"manifest.json"),
             "passed":r["passed"],"scope":"local configured backend; not external generalizability"}
        dump_json(root/"receipt.json",out); return out
    except Exception as exc:
        dump_json(root/"receipt.json",{"state":"FAILED","error_type":type(exc).__name__})
        raise
