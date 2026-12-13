"""Local, explicitly configured model adapters. Never accept arbitrary shell commands."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from ..ai import monai_infer, nnunet_predict
from ..exchange.bundle import digest
from ..io.volume import read_volume, write_volume
from .contracts import Registry, inventory_digest, normalize_device, resolve_device

def _trusted_dir(path, expected):
    p = Path(path).absolute()
    if inventory_digest(p) != expected:
        raise ValueError("model asset inventory SHA256 mismatch")
    return p

def monai(volume,spec,*,device,model_path,roi_size,mean,std,overlap=.25,streaming_classes=None,max_host_bytes=4_000_000_000):
    """TorchScript file is user-provisioned and trusted, not fetched."""
    import torch
    path = Path(model_path)
    if path.is_symlink() or not path.is_file() or digest(path) != spec.asset_sha256:
        raise ValueError("TorchScript SHA256 mismatch")
    model = torch.jit.load(str(path),map_location=device)
    if streaming_classes is None:
        result = monai_infer(volume,model,tuple(roi_size),mean=mean,std=std,device=device,overlap=overlap)
    else:
        from .streaming import streaming_infer
        result=streaming_infer(volume,model,classes=streaming_classes,roi_size=tuple(roi_size),mean=mean,std=std,device=device,overlap=overlap,max_host_bytes=max_host_bytes)
    if digest(path) != spec.asset_sha256:
        raise ValueError("model changed during inference")
    return result

def nnunet(volume,spec,*,device,model_folder,folds,checkpoint_name="checkpoint_final.pth"):
    folder = _trusted_dir(model_folder,spec.asset_sha256)
    if Path(checkpoint_name).name != checkpoint_name or not checkpoint_name.endswith((".pth",".safetensors")):
        raise ValueError("checkpoint must be a local basename")
    from .nnunet_checkpoint import exact_checkpoint
    if not folds or any(not (type(x) is int and x>=0 or x=="all") for x in folds): raise ValueError("explicit safe nnU-Net folds required")
    for fold in folds: exact_checkpoint(folder/f"fold_{fold}",checkpoint_name)
    result = nnunet_predict(volume,folder,folds=folds,checkpoint_name=checkpoint_name,device=device)
    _trusted_dir(folder,spec.asset_sha256)
    return result

def nvidia(volume,spec,*,device,skills_root,python,weights_root,script_sha256,timeout=1800):
    """Run an installed NVIDIA skill. Explicitly provision all dependencies first.

    For CTMR weights_root must be the upstream bundle directory; for CT it
    must be the actual bundle directory beneath the installed skill.
    Do not log upstream output (it may contain identifying paths).
    """
    root = Path(skills_root).resolve(strict=True)
    executable = Path(python).absolute()
    if not executable.is_file() or type(timeout) not in (int,float) or not 0 < timeout <= 86400:
        raise ValueError("local Python executable and bounded timeout required")
    if spec.backend == "nv-segment-ct":
        if spec.modality != "CT_BODY":
            raise ValueError("CT-only backend")
        rel = "skills/nv-segment-ct/scripts/run_vista3d.py"
        expected = root/"skills/nv-segment-ct/bundle"
        if Path(weights_root).resolve() != expected.resolve():
            raise ValueError("CT skill bundle must be the verified weight directory")
    elif spec.backend == "nv-segment-ctmr":
        if device != "cuda:0":
            raise ValueError("CTMR currently requires CUDA device 0 in its isolated environment")
        rel = "skills/nv-segment-ctmr/scripts/run_ctmr.py"
    else:
        raise ValueError("unknown NVIDIA skill")
    script = root/rel
    if script.is_symlink() or not script.is_file() or digest(script) != script_sha256:
        raise ValueError("NVIDIA script SHA256 mismatch")
    weights = _trusted_dir(weights_root,spec.asset_sha256)
    with tempfile.TemporaryDirectory(prefix="eon-ai-") as d:
        work = Path(d).resolve()
        src, out = work/"image.nii.gz",work/"out"
        out.mkdir()
        write_volume(volume,src)
        argv = [str(executable),str(script),str(src),"--output-dir",str(out),
                "--label-prompts",",".join(map(str,spec.labels))]
        env = os.environ.copy()
        env.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
        if spec.backend == "nv-segment-ctmr":
            env["NV_SEGMENT_CTMR_ROOT"] = str(weights)
            argv += ["--modality",spec.modality,"--device","cuda"]
        else:
            argv += ["--device",device]
        # Verify CUDA inside the isolated interpreter, preserving scheduler
        # CUDA_VISIBLE_DEVICES and avoiding an unnecessary host torch import.
        if device.startswith("cuda:"):
            index=int(device.split(":")[1])
            probe=[str(executable),"-c","import sys,torch; i=int(sys.argv[1]); sys.exit(0 if torch.cuda.is_available() and i<torch.cuda.device_count() else 2)",str(index)]
            try:
                checked=subprocess.run(probe,cwd=root,env=env,capture_output=True,timeout=min(timeout,60),check=False)
            except subprocess.TimeoutExpired:
                raise RuntimeError("isolated CUDA probe timed out") from None
            if checked.returncode: raise RuntimeError("requested CUDA device unavailable in isolated NVIDIA runtime")
        try:
            p = subprocess.run(argv,cwd=root,env=env,capture_output=True,text=True,timeout=timeout,check=False)
        except subprocess.TimeoutExpired:
            raise RuntimeError("NVIDIA skill timed out") from None
        if p.returncode:
            raise RuntimeError("NVIDIA skill failed; inspect the isolated runtime locally")
        try:
            report = json.loads(p.stdout)
            if report.get("error") or report.get("invocation",{}).get("exit_code",0) != 0:
                raise ValueError("upstream failure")
            info = report["output"]
            if info.get("label_set_valid") is not True or not info.get("path"):
                raise ValueError("invalid upstream label output")
            candidate = Path(info["path"])
            if not candidate.is_absolute():
                candidate = root/candidate
            candidate = candidate.resolve(strict=True)
            if not candidate.is_relative_to(out) or not candidate.is_file():
                raise ValueError("upstream mask outside run directory")
        except (KeyError,TypeError,ValueError,OSError):
            raise RuntimeError("invalid NVIDIA output contract") from None
        label = read_volume(candidate,"label")
    _trusted_dir(weights,spec.asset_sha256)
    if digest(script) != script_sha256:
        raise ValueError("NVIDIA script changed during inference")
    return label

def totalsegmentator(volume,spec,*,device,weights_root,task,roi_subset=None,allow_network=False):
    """Uses upstream multilabel NIfTI output, not a reconstructed label dictionary.

    Upstream may retrieve missing assets; explicit opt-in is required.
    The operator must restrict network access and cache permissions externally
    when processing sensitive local data. A changed cache fails qualification.
    """
    if allow_network is not True:
        raise ValueError("TotalSegmentator may fetch assets; explicit network permission required")
    from totalsegmentator.python_api import totalsegmentator as predict
    from totalsegmentator.config import get_totalseg_dir,get_weights_dir
    if (task,spec.modality) not in (("total","CT_BODY"),("total_mr","MRI_BODY")):
        raise ValueError("explicit supported task/modality required")
    folder = _trusted_dir(weights_root,spec.asset_sha256)
    if Path(get_weights_dir()).resolve() != folder.resolve():
        raise ValueError("set TOTALSEG_WEIGHTS_PATH to the verified model weights directory")
    # The upstream config includes mutable prediction counters and telemetry.
    # It must NOT be included in the immutable model weights inventory.
    config_path=Path(get_totalseg_dir())/"config.json"
    if config_path.is_relative_to(folder) or config_path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("mutable runtime config must be outside immutable weights")
    if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")).get("send_usage_stats") is not False:
        raise ValueError("initialize TotalSegmentator locally and explicitly disable usage statistics before processing data")
    with tempfile.TemporaryDirectory(prefix="eon-ai-") as d:
        src,out = Path(d)/"image.nii.gz",Path(d)/"labels.nii.gz"
        write_volume(volume,src)
        predict(str(src),str(out),ml=True,task=task,device=device,roi_subset=roi_subset,quiet=True)
        label = read_volume(out,"label")
    _trusted_dir(folder,spec.asset_sha256)
    return label

def default_registry():
    reg = Registry()
    for name,fn in (("monai",monai),("nnunet",nnunet),("nv-segment-ct",nvidia),
                    ("nv-segment-ctmr",nvidia),("totalsegmentator",totalsegmentator)):
        reg.register(name,fn,device_resolver=normalize_device if fn is nvidia else resolve_device)
    return reg
