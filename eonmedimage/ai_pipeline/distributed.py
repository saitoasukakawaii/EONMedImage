"""Distributed training primitive with true DDP gradient synchronization.

Caller launches ranks with torchrun. This module owns no scheduler resources.
Equal per-rank batch counts are required; no padded duplicate patient cases.
"""
import os
import numpy as np

def partition_indices(count,world_size,rank,*,seed,epoch):
    if any(type(x)is not int for x in (count,world_size,rank,seed,epoch)) or count<1 or world_size<1 or not 0<=rank<world_size or seed<0 or epoch<0:
        raise ValueError("invalid distributed partition")
    if count%world_size: raise ValueError("equal disjoint rank batches required; no duplicate padding")
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
    return rng.permutation(count)[rank::world_size].tolist()

def initialize_ddp(model,*,backend,device):
    import torch
    import torch.distributed as dist
    if backend not in ("gloo","nccl") or device not in ("cpu","cuda") or (backend=="nccl")!=(device=="cuda"):
        raise ValueError("Gloo CPU or NCCL GPU explicitly required")
    if not all(k in os.environ for k in ("RANK","WORLD_SIZE","LOCAL_RANK","MASTER_ADDR","MASTER_PORT")):
        raise ValueError("launch with torchrun")
    rank,world,local=[int(os.environ[k]) for k in ("RANK","WORLD_SIZE","LOCAL_RANK")]
    if world<2 or not 0<=rank<world or local<0 or dist.is_initialized():
        raise ValueError("new multi-rank process group required")
    if device=="cuda":
        if not torch.cuda.is_available() or local>=torch.cuda.device_count(): raise RuntimeError("CUDA rank unavailable")
        torch.cuda.set_device(local); actual=torch.device("cuda",local)
    else: actual=torch.device("cpu")
    from datetime import timedelta
    dist.init_process_group(backend=backend,init_method="env://",timeout=timedelta(seconds=120))
    return torch.nn.parallel.DistributedDataParallel(model.to(actual),device_ids=[local] if device=="cuda" else None),actual

def synchronized_step(ddp,optimizer,batches,loss_fn,*,device):
    """One equally weighted gradient accumulation step with no_sync.

    Equal microbatch counts and sample counts are enforced collectively.
    Returns all-rank mean loss. Nonfinite gradients fail before optimizer step.
    """
    import torch
    import torch.distributed as dist
    from contextlib import nullcontext
    batches=list(batches)
    if not dist.is_initialized() or not isinstance(ddp,torch.nn.parallel.DistributedDataParallel): raise ValueError("active DDP required")
    count=torch.tensor([len(batches),sum(int(x.shape[0]) for x,y in batches)],device=device,dtype=torch.long)
    lo=count.clone(); hi=count.clone(); dist.all_reduce(lo,op=dist.ReduceOp.MIN); dist.all_reduce(hi,op=dist.ReduceOp.MAX)
    if not torch.equal(lo,hi) or int(lo[0])==0 or int(lo[1])==0: raise ValueError("equal nonempty rank batches required")
    optimizer.zero_grad(set_to_none=True); total=torch.zeros((),device=device)
    for i,(x,y) in enumerate(batches):
        x,y=x.to(device),y.to(device)
        with ddp.no_sync() if i<len(batches)-1 else nullcontext():
            loss=loss_fn(ddp(x),y)
            ok=torch.tensor(int(loss.ndim==0 and torch.isfinite(loss)),device=device)
            dist.all_reduce(ok,op=dist.ReduceOp.MIN)
            if not int(ok): raise ValueError("nonfinite distributed loss")
            weight=x.shape[0]/int(count[1])
            (loss*weight).backward(); total+=loss.detach()*weight
    finite=all(p.grad is None or torch.isfinite(p.grad).all() for p in ddp.parameters())
    flag=torch.tensor(int(finite),device=device); dist.all_reduce(flag,op=dist.ReduceOp.MIN)
    if not int(flag): raise ValueError("nonfinite distributed gradients")
    optimizer.step(); dist.all_reduce(total); return float(total.cpu())/dist.get_world_size()
