"""Synthetic FSDP2 / DCP checkpoint continuation probe.

This is deliberately separate from medical training. CUDA FSDP2 is
never inferred from the CPU DDP control. Same-world-size replay only.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path

from ..exchange.bundle import digest
from .native_pair import archive_pair

SCHEMA="eonmedimage.ai.shard-replay.v1"


def _read(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(path.read_text(encoding="utf-8"))


def _policy(p):
    if (not isinstance(p,dict) or set(p)!={"schema","mode","world_size","channels","patch_size","seed","learning_rate"}
            or p["schema"]!=SCHEMA or p["mode"] not in ("ddp_cpu_control","fsdp2_cuda")
            or type(p["world_size"]) is not int or not 2<=p["world_size"]<=8
            or type(p["channels"]) is not int or not 4<=p["channels"]<=32
            or not isinstance(p["patch_size"],list) or len(p["patch_size"])!=3
            or any(type(v) is not int or v<2 for v in p["patch_size"])
            or math.prod(p["patch_size"])>1000000
            or type(p["seed"]) is not int or not 0<=p["seed"]<2**31
            or type(p["learning_rate"]) not in (int,float) or not math.isfinite(p["learning_rate"])
            or p["learning_rate"]<=0):
        raise ValueError("explicit bounded synthetic shard replay policy required")


def _files(root):
    root=Path(root)
    if root.is_symlink() or not root.is_dir() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("unsafe checkpoint directory")
    files={p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    if not files or ".metadata" not in files:
        raise ValueError("missing DCP metadata or shards")
    return files


def _tree(x):
    """Local tensor digest plus global DTensor metadata; no all-gather of weights."""
    import torch
    from torch.distributed.tensor import DTensor
    if isinstance(x,torch.Tensor):
        local=x.to_local() if isinstance(x,DTensor) else x
        raw=local.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        out={"shape":list(x.shape),"local_shape":list(local.shape),"dtype":str(x.dtype),
             "sha256":hashlib.sha256(raw).hexdigest()}
        if isinstance(x,DTensor):
            out.update(placements=[str(p) for p in x.placements],mesh_shape=list(x.device_mesh.mesh.shape))
        return out
    if isinstance(x,dict):
        return {str(k):_tree(v) for k,v in sorted(x.items(),key=lambda kv:str(kv[0]))}
    if isinstance(x,(tuple,list)):
        return [_tree(v) for v in x]
    if x is None or type(x) in (bool,int,float,str):
        return x
    raise ValueError("unsupported checkpoint state value: "+type(x).__name__)


def _signature(model,optimizer):
    from torch.distributed.checkpoint.state_dict import get_state_dict
    m,o=get_state_dict(model,optimizer)
    def sig(x):
        return hashlib.sha256(json.dumps(_tree(x),sort_keys=True,allow_nan=False,
                                         separators=(",",":")).encode()).hexdigest()
    return {"model_sha256":sig(m),"optimizer_sha256":sig(o)}


def _shard_counts(model):
    from torch.distributed.tensor import DTensor
    total=local=sharded=0
    for p in model.parameters():
        total+=p.numel()
        if isinstance(p,DTensor):
            local+=p.to_local().numel()
            sharded+=1
        else:
            local+=p.numel()
    return {"global_parameter_elements":total,"local_parameter_elements":local,
            "dtensor_parameters":sharded}


def run(spec_path,destination):
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict
    from .partial_hpc import _rank_context,_rank0
    from .partial_training import DissectionNet,partial_loss
    spec_sha=digest(spec_path); p=_read(spec_path); _policy(p)
    use_fsdp=p["mode"]=="fsdp2_cuda"
    rank,world,device=_rank_context({"world_size":p["world_size"],"device":"cuda" if use_fsdp else "cpu",
                                    "precision":"fp32","timeout_s":600})
    root=Path(destination).absolute()
    old=torch.are_deterministic_algorithms_enabled()
    try:
        def prepare():
            if root.exists() or root.is_symlink():
                raise FileExistsError(root)
            root.mkdir(parents=True)
        _rank0(rank,world,prepare)
        torch.use_deterministic_algorithms(True)
        if use_fsdp:
            from torch.distributed.fsdp import fully_shard
            from torch.distributed.device_mesh import init_device_mesh
            mesh=init_device_mesh("cuda",(world,))
        def make(seed):
            torch.manual_seed(seed)
            net=DissectionNet(p["channels"]).to(device)
            if use_fsdp:
                # Root FSDP2 group intentionally isolates checkpoint
                # correctness from a future fine-grained wrap policy.
                fully_shard(net,mesh=mesh,reshard_after_forward=True)
                model=net
            else:
                model=torch.nn.parallel.DistributedDataParallel(net,broadcast_buffers=False)
            return model,torch.optim.AdamW(model.parameters(),lr=p["learning_rate"])
        def step(model,opt,index):
            rng=np.random.default_rng(np.random.SeedSequence([p["seed"],rank,index]))
            shape=tuple(p["patch_size"])
            x=torch.from_numpy(rng.standard_normal((1,1,*shape),dtype=np.float32)).to(device)
            y=torch.from_numpy(rng.integers(0,7,size=(1,*shape),dtype=np.int64)).to(device)
            ex=torch.ones((1,7),dtype=torch.bool,device=device)
            opt.zero_grad(set_to_none=True)
            loss=partial_loss(model(x),y,ex,dice_weight=0.,thin_weight=0.)
            flag=torch.tensor(int(torch.isfinite(loss)),device=device)
            dist.all_reduce(flag,op=dist.ReduceOp.MIN)
            if not int(flag):
                raise ValueError("nonfinite synthetic loss")
            loss.backward()
            # Check local shards before stepping; DTensor global operations
            # are unnecessary for the finite gate.
            from torch.distributed.tensor import DTensor
            def finite(v):
                v=v.to_local() if isinstance(v,DTensor) else v
                return bool(torch.isfinite(v).all())
            flag=torch.tensor(int(all(v.grad is None or finite(v.grad) for v in model.parameters())),device=device)
            dist.all_reduce(flag,op=dist.ReduceOp.MIN)
            if not int(flag):
                raise ValueError("nonfinite local gradient shard")
            opt.step()
            if not all(finite(v) for v in model.parameters()):
                raise ValueError("nonfinite local parameter shard")
            return float(loss.detach())
        model,opt=make(p["seed"])
        shards=_shard_counts(model)
        if use_fsdp and (not shards["dtensor_parameters"]
                         or shards["local_parameter_elements"]>=shards["global_parameter_elements"]):
            raise ValueError("FSDP2 parameters were not actually sharded")
        first=step(model,opt,0)
        saved=_signature(model,opt)
        ms,os_=get_state_dict(model,opt)
        checkpoint=root/"dcp"
        dcp.save({"model":ms,"optimizer":os_},checkpoint_id=checkpoint)
        del ms,os_
        files=_rank0(rank,world,lambda:_files(checkpoint))
        expected_loss=step(model,opt,1)
        expected=_signature(model,opt)
        del model,opt
        gc.collect()
        if use_fsdp:
            torch.cuda.empty_cache()
        # Independently initialize new model and optimizer. The dry
        # synthetic step materializes AdamW states before DCP loads them.
        model,opt=make(p["seed"]+1)
        step(model,opt,2)
        ms,os_=get_state_dict(model,opt)
        state={"model":ms,"optimizer":os_}
        dcp.load(state,checkpoint_id=checkpoint)
        incompatible=set_state_dict(model,opt,model_state_dict=state["model"],optim_state_dict=state["optimizer"])
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError("DCP model keys differ")
        del state,ms,os_
        restored=_signature(model,opt)
        actual_loss=step(model,opt,1)
        actual=_signature(model,opt)
        row={"rank":rank,**shards,"first_loss":first,"expected_next_loss":expected_loss,
             "restored_next_loss":actual_loss,"saved":saved,"restored":restored,
             "expected_next":expected,"actual_next":actual,
             "passed":saved==restored and expected==actual and expected_loss==actual_loss}
        rows=[None]*world
        dist.all_gather_object(rows,row)
        def publish():
            if digest(spec_path)!=spec_sha or files!=_files(checkpoint):
                raise ValueError("spec or checkpoint changed")
            result={"schema":SCHEMA+".result","spec_sha256":spec_sha,"policy":p,
                    "torch":str(torch.__version__),"cuda_build":torch.version.cuda,
                    "implementation_sha256":digest(Path(__file__)),"checkpoint_files":files,
                    "ranks":rows,"passed":all(r["passed"] for r in rows),
                    "scope":"same-layout synthetic model/AdamW checkpoint replay only; not medical training or GPU scaling"}
            return {"result_sha256":archive_pair(root/"result.json",result),**result}
        return _rank0(rank,world,publish) if world>1 else publish()
    finally:
        torch.use_deterministic_algorithms(old)
        if dist.is_initialized():
            dist.destroy_process_group()


def verify(spec,root,sha):
    root=Path(root); p=_read(spec); _policy(p)
    if root.is_symlink() or digest(root/"result.json")!=sha:
        raise ValueError("pinned result identity differs")
    r=_read(root/"result.json")
    if (r["schema"]!=SCHEMA+".result" or r["spec_sha256"]!=digest(spec) or r["policy"]!=p
            or r["implementation_sha256"]!=digest(Path(__file__)) or r["checkpoint_files"]!=_files(root/"dcp")
            or sorted(v["rank"] for v in r["ranks"])!=list(range(p["world_size"]))):
        raise ValueError("shard replay contract differs")
    for row in r["ranks"]:
        passed=row["saved"]==row["restored"] and row["expected_next"]==row["actual_next"] and row["expected_next_loss"]==row["restored_next_loss"]
        if row["passed"]!=passed or p["mode"]=="fsdp2_cuda" and (
                row["dtensor_parameters"]<1 or row["local_parameter_elements"]>=row["global_parameter_elements"]):
            raise ValueError("shard replay gate arithmetic differs")
    if r["passed"]!=all(v["passed"] for v in r["ranks"]):
        raise ValueError("aggregate replay gate differs")
    return {"result_sha256":sha,**r}


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__); sub=q.add_subparsers(dest="command",required=True)
    a=sub.add_parser("run"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("verify"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("sha256")
    a=q.parse_args(argv)
    r=run(a.spec,a.output) if a.command=="run" else verify(a.spec,a.output,a.sha256)
    if int(os.environ.get("RANK","0"))==0:
        print(json.dumps(r,allow_nan=False))
    return 0 if r["passed"] else 2


if __name__=="__main__":
    raise SystemExit(main())
