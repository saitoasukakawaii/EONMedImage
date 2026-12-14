"""Cross-world-size DCP replay of a bounded synthetic training model.

Separate source and target invocations. Full CPU model/optimizer states
are retained only for this small correctness oracle; not production
checkpoint migration or a memory-scalable FSDP training path.
"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile

from ..exchange.bundle import digest,dump_json
from .shard_replay import _files,_shard_counts

SCHEMA="eonmedimage.ai.cross-rank-dcp.v1"


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _policy(spec):
    d=_read(spec)
    if (set(d)!={"schema","mode","source_world","target_world","global_batch","channels",
                "patch_size","seed","learning_rate","atol","rtol"}
            or d["schema"]!=SCHEMA or d["mode"] not in ("ddp_cpu_control","fsdp2_cuda")
            or any(type(d[k]) is not int or not 1<=d[k]<=8 for k in ("source_world","target_world"))
            or d["source_world"]==d["target_world"] or d["mode"]=="fsdp2_cuda" and min(d["source_world"],d["target_world"])<2
            or type(d["global_batch"]) is not int or not 1<=d["global_batch"]<=32
            or any(d["global_batch"]%d[k] for k in ("source_world","target_world"))
            or type(d["channels"]) is not int or not 4<=d["channels"]<=8
            or not isinstance(d["patch_size"],list) or len(d["patch_size"])!=3
            or any(type(n) is not int or not 2<=n<=16 for n in d["patch_size"])
            or type(d["seed"]) is not int or not 0<=d["seed"]<2**31
            or any(type(d[k]) not in (int,float) or not math.isfinite(d[k]) or d[k]<0 for k in ("learning_rate","atol","rtol"))
            or d["learning_rate"]<=0 or d["atol"]>1e-3 or d["rtol"]>1e-2):
        raise ValueError("explicit bounded cross-rank correctness policy required")
    return d


def _context(p,world):
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    rank=int(os.environ.get("RANK","-1")); local=int(os.environ.get("LOCAL_RANK","-1"))
    if (int(os.environ.get("WORLD_SIZE","0"))!=world or int(os.environ.get("LOCAL_WORLD_SIZE","0"))!=world
            or rank!=local or not 0<=rank<world or dist.is_initialized()):
        raise ValueError("exact single-node torchrun rank layout required")
    cuda=p["mode"]=="fsdp2_cuda"
    if cuda:
        if not torch.cuda.is_available() or rank>=torch.cuda.device_count(): raise RuntimeError("requested CUDA unavailable")
        torch.cuda.set_device(rank)
    device=torch.device("cuda",rank) if cuda else torch.device("cpu")
    dist.init_process_group("nccl" if cuda else "gloo",timeout=timedelta(seconds=180))
    return rank,device


def _rank0(rank,fn):
    import torch.distributed as dist
    result=None
    if rank==0:
        try: result={"ok":True,"value":fn()}
        except Exception as exc: result={"ok":False,"error":type(exc).__name__}
    packet=[result]; dist.broadcast_object_list(packet,src=0)
    if not packet[0]["ok"]: raise RuntimeError("rank-zero operation failed: "+packet[0]["error"])
    return packet[0]["value"]


def _model(p,device,world,seed):
    import torch
    from .partial_training import DissectionNet
    torch.manual_seed(seed)
    net=DissectionNet(p["channels"]).to(device)
    if p["mode"]=="fsdp2_cuda":
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.device_mesh import init_device_mesh
        fully_shard(net,mesh=init_device_mesh("cuda",(world,)),reshard_after_forward=True)
        model=net
    else:
        model=torch.nn.parallel.DistributedDataParallel(net,broadcast_buffers=False)
    return model,torch.optim.AdamW(model.parameters(),lr=p["learning_rate"])


def _step(p,model,opt,rank,world,device,index):
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor
    local=p["global_batch"]//world; shape=tuple(p["patch_size"])
    x=[]; y=[]
    for i in range(local):
        rng=np.random.default_rng(np.random.SeedSequence([p["seed"],index,rank*local+i]))
        x.append(rng.standard_normal((1,*shape),dtype=np.float32))
        y.append(rng.integers(0,7,size=shape,dtype=np.int64))
    x=torch.from_numpy(np.stack(x)).to(device); y=torch.from_numpy(np.stack(y)).to(device)
    opt.zero_grad(set_to_none=True)
    # Fully exhaustive equal-size synthetic patches. Plain CE uses the
    # exact same global objective regardless of rank count.
    loss=torch.nn.functional.cross_entropy(model(x),y)
    flag=torch.tensor(int(torch.isfinite(loss)),device=device); dist.all_reduce(flag,op=dist.ReduceOp.MIN)
    if not int(flag): raise ValueError("nonfinite loss")
    loss.backward()
    def finite(v):
        return bool(torch.isfinite(v.to_local() if isinstance(v,DTensor) else v).all())
    flag=torch.tensor(int(all(v.grad is None or finite(v.grad) for v in model.parameters())),device=device)
    dist.all_reduce(flag,op=dist.ReduceOp.MIN)
    if not int(flag): raise ValueError("nonfinite gradient")
    opt.step()
    flag=torch.tensor(int(all(finite(v) for v in model.parameters())),device=device)
    dist.all_reduce(flag,op=dist.ReduceOp.MIN)
    if not int(flag): raise ValueError("nonfinite parameter")
    score=loss.detach().clone(); dist.all_reduce(score)
    return float(score/world)


def _clone(x):
    import torch
    if isinstance(x,torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x,dict):
        return {k:_clone(v) for k,v in x.items()}
    if isinstance(x,list):
        return [_clone(v) for v in x]
    if isinstance(x,tuple):
        return tuple(_clone(v) for v in x)
    if x is None or type(x) in (bool,int,float,str):
        return x
    raise ValueError("unsupported state entry "+type(x).__name__)


def _full(model,opt,rank):
    from torch.distributed.checkpoint.state_dict import get_state_dict,StateDictOptions
    a,b=get_state_dict(model,opt,options=StateDictOptions(full_state_dict=True,cpu_offload=True))
    return _clone({"model":a,"optimizer":b}) if rank==0 else None


def compare_state(a,b,*,atol,rtol):
    """Exact structural equality and finite tensor checks, bounded oracle."""
    import torch
    stats={"tensor_count":0,"tensor_elements":0,"max_abs_error":0.,"mismatched_elements":0,"passed":True}
    def walk(x,y):
        if isinstance(x,torch.Tensor):
            if not isinstance(y,torch.Tensor) or x.shape!=y.shape or x.dtype!=y.dtype:
                stats["passed"]=False; return
            stats["tensor_count"]+=1; stats["tensor_elements"]+=x.numel()
            if x.is_floating_point():
                if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                    stats["passed"]=False; return
                diff=(x.double()-y.double()).abs()
                if diff.numel(): stats["max_abs_error"]=max(stats["max_abs_error"],float(diff.max()))
                mismatch=int((diff>atol+rtol*x.double().abs()).sum())
            else:
                mismatch=int((x!=y).sum())
            stats["mismatched_elements"]+=mismatch
            stats["passed"]=stats["passed"] and not mismatch
        elif isinstance(x,dict):
            if not isinstance(y,dict) or set(x)!=set(y):
                stats["passed"]=False; return
            for k in x: walk(x[k],y[k])
        elif isinstance(x,(tuple,list)):
            if type(x)!=type(y) or len(x)!=len(y):
                stats["passed"]=False; return
            for i,j in zip(x,y): walk(i,j)
        elif type(x)!=type(y) or x!=y:
            stats["passed"]=False
    walk(a,b)
    if not stats["tensor_count"]: stats["passed"]=False
    return stats


def _rank_rows(p,model,world,rank,device):
    import torch
    import torch.distributed as dist
    row={"rank":rank,**_shard_counts(model),"device":device.type,
         "torch":str(torch.__version__),"cuda_build":torch.version.cuda}
    rows=[None]*world; dist.all_gather_object(rows,row)
    if p["mode"]=="fsdp2_cuda" and any(not r["dtensor_parameters"] or
            r["local_parameter_elements"]>=r["global_parameter_elements"] for r in rows):
        raise ValueError("actual FSDP2 parameter sharding required")
    return rows


def _stage(root,rank):
    def create():
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        root.parent.mkdir(parents=True,exist_ok=True)
        return tempfile.mkdtemp(prefix=".cross-rank-",dir=root.parent)
    return Path(_rank0(rank,create))


def save(spec,destination):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict
    p=_policy(spec); spec_sha=digest(spec); world=p["source_world"]
    rank,device=_context(p,world); root=Path(destination).absolute()
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        stage=_stage(root,rank)
        model,opt=_model(p,device,world,p["seed"])
        rows=_rank_rows(p,model,world,rank,device)
        first_loss=_step(p,model,opt,rank,world,device,0)
        a,b=get_state_dict(model,opt)
        dcp.save({"model":a,"optimizer":b},checkpoint_id=stage/"dcp")
        del a,b
        saved=_full(model,opt,rank)
        next_loss=_step(p,model,opt,rank,world,device,1)
        expected=_full(model,opt,rank)
        def publish():
            torch.save({"saved":saved,"next":expected},stage/"reference.pt")
            if digest(spec)!=spec_sha or root.exists() or root.is_symlink(): raise ValueError("frozen source changed")
            r={"schema":SCHEMA+".source","spec_sha256":spec_sha,"policy":p,
               "implementation_sha256":digest(Path(__file__)),"ranks":rows,"first_loss":first_loss,
               "next_loss":next_loss,"dcp_files":_files(stage/"dcp"),
               "reference_sha256":digest(stage/"reference.pt")}
            dump_json(stage/"receipt.json",r); os.rename(stage,root)
            return {"receipt_sha256":digest(root/"receipt.json"),**r}
        return _rank0(rank,publish)
    finally:
        torch.use_deterministic_algorithms(old)
        if dist.is_initialized(): dist.destroy_process_group()


def _source(spec,source,sha):
    p=_policy(spec); root=Path(source)
    if root.is_symlink() or digest(root/"receipt.json")!=sha:
        raise ValueError("pinned source receipt differs")
    r=_read(root/"receipt.json")
    if (r["schema"]!=SCHEMA+".source" or r["spec_sha256"]!=digest(spec) or r["policy"]!=p
            or r["implementation_sha256"]!=digest(Path(__file__))
            or r["dcp_files"]!=_files(root/"dcp") or (root/"reference.pt").is_symlink()
            or r["reference_sha256"]!=digest(root/"reference.pt")
            or sorted(v["rank"] for v in r["ranks"])!=list(range(p["source_world"]))):
        raise ValueError("source checkpoint assets differ")
    return p,r


def _comparison(p,source,target,source_loss,target_loss):
    import torch
    a=torch.load(source,map_location="cpu",weights_only=True)
    b=torch.load(target,map_location="cpu",weights_only=True)
    saved={k:compare_state(a["saved"][k],b["saved"][k],atol=0.,rtol=0.) for k in ("model","optimizer")}
    following={k:compare_state(a["next"][k],b["next"][k],atol=p["atol"],rtol=p["rtol"]) for k in ("model","optimizer")}
    loss_pass=math.isfinite(source_loss) and math.isfinite(target_loss) and abs(source_loss-target_loss)<=p["atol"]+p["rtol"]*abs(source_loss)
    return {"restored":saved,"next_update":following,"next_loss_abs_error":abs(source_loss-target_loss),
            "passed":loss_pass and all(v["passed"] for v in (*saved.values(),*following.values()))}


def restore(spec,source,source_sha,destination):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict
    p,r=_source(spec,source,source_sha); world=p["target_world"]
    rank,device=_context(p,world); root=Path(destination).absolute(); source=Path(source)
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        stage=_stage(root,rank)
        model,opt=_model(p,device,world,p["seed"]+1)
        rows=_rank_rows(p,model,world,rank,device)
        # Initialize AdamW tensors before loading; the state is then
        # entirely overwritten from the source DCP checkpoint.
        _step(p,model,opt,rank,world,device,2)
        m,o=get_state_dict(model,opt); state={"model":m,"optimizer":o}
        dcp.load(state,checkpoint_id=source/"dcp")
        incompatible=set_state_dict(model,opt,model_state_dict=state["model"],optim_state_dict=state["optimizer"])
        if incompatible.missing_keys or incompatible.unexpected_keys: raise ValueError("restored model keys differ")
        del m,o,state
        saved=_full(model,opt,rank)
        actual_loss=_step(p,model,opt,rank,world,device,1)
        following=_full(model,opt,rank)
        def publish():
            torch.save({"saved":saved,"next":following},stage/"actual.pt")
            scored=_comparison(p,source/"reference.pt",stage/"actual.pt",r["next_loss"],actual_loss)
            _source(spec,source,source_sha)
            q={"schema":SCHEMA+".target","spec_sha256":digest(spec),"source_receipt_sha256":source_sha,
               "policy":p,"ranks":rows,"actual_sha256":digest(stage/"actual.pt"),
               "next_loss":actual_loss,"comparison":scored,
               "scope":"bounded synthetic DCP cross-world-size replay, not production checkpoint migration"}
            dump_json(stage/"receipt.json",q)
            if root.exists() or root.is_symlink(): raise FileExistsError(root)
            os.rename(stage,root)
            return {"receipt_sha256":digest(root/"receipt.json"),**q}
        return _rank0(rank,publish)
    finally:
        torch.use_deterministic_algorithms(old)
        if dist.is_initialized(): dist.destroy_process_group()


def verify(spec,source,source_sha,target,target_sha):
    p,r=_source(spec,source,source_sha); root=Path(target)
    if root.is_symlink() or digest(root/"receipt.json")!=target_sha:
        raise ValueError("pinned target receipt differs")
    q=_read(root/"receipt.json")
    if (q["schema"]!=SCHEMA+".target" or q["spec_sha256"]!=digest(spec)
            or q["source_receipt_sha256"]!=source_sha or q["policy"]!=p
            or (root/"actual.pt").is_symlink() or q["actual_sha256"]!=digest(root/"actual.pt")
            or sorted(v["rank"] for v in q["ranks"])!=list(range(p["target_world"]))):
        raise ValueError("target state assets differ")
    fresh=_comparison(p,Path(source)/"reference.pt",root/"actual.pt",r["next_loss"],q["next_loss"])
    if q["comparison"]!=fresh: raise ValueError("independent replay comparison differs")
    return {"receipt_sha256":target_sha,**q}


def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__); sub=a.add_subparsers(dest="command",required=True)
    q=sub.add_parser("save"); q.add_argument("spec"); q.add_argument("output")
    for cmd in ("restore","verify"):
        q=sub.add_parser(cmd); q.add_argument("spec"); q.add_argument("source"); q.add_argument("source_sha"); q.add_argument("output")
        if cmd=="verify": q.add_argument("target_sha")
    args=a.parse_args(argv)
    r=save(args.spec,args.output) if args.command=="save" else restore(args.spec,args.source,args.source_sha,args.output) if args.command=="restore" else verify(args.spec,args.source,args.source_sha,args.output,args.target_sha)
    if int(os.environ.get("RANK","0"))==0: print(json.dumps(r,allow_nan=False))
    return 0 if args.command=="save" or r["comparison"]["passed"] else 2


if __name__=="__main__": raise SystemExit(main())
