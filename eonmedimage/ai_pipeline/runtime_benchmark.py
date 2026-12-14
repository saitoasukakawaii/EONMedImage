"""Measured synthetic DissectionNet training microbenchmarks.

No medical data, pretrained weight, production training checkpoint or
native solver result is touched. Use torchrun for single-node scaling.
"""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..exchange.bundle import digest
from . import partial_hpc as hpc
from .partial_training import DissectionNet,partial_loss
from .prefetch import ordered_batches,device_batches
from .native_pair import archive_pair

SCHEMA="eonmedimage.ai.runtime-benchmark.v1"
CODE=("runtime_benchmark.py","prefetch.py","partial_hpc.py","partial_training.py","multiscale.py")


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _policy(p):
    keys={"schema","scaling","device","world_size","precision","compile","channels","patch_size",
          "batch","warmup_steps","measured_steps","seed","learning_rate","prefetch_depth",
          "async_copy","max_host_batch_bytes"}
    if (not isinstance(p,dict) or set(p)!=keys or p["schema"]!=SCHEMA
            or p["scaling"] not in ("strong","weak") or p["device"] not in ("cpu","cuda")
            or p["precision"] not in ("fp32","bf16","fp16") or p["compile"] not in ("none","inductor","eager")
            or p["device"]=="cpu" and p["precision"]=="fp16"
            or type(p["channels"]) is not int or not 4<=p["channels"]<=32
            or not isinstance(p["patch_size"],list) or len(p["patch_size"])!=3
            or any(type(n) is not int or n<2 for n in p["patch_size"]) or math.prod(p["patch_size"])>2000000
            or any(type(p[k]) is not int or p[k]<1 for k in ("world_size","batch","warmup_steps",
                                                             "measured_steps","max_host_batch_bytes"))
            or p["world_size"]>32 or p["batch"]>128 or p["warmup_steps"]>10000 or p["measured_steps"]>10000
            or type(p["seed"]) is not int or not 0<=p["seed"]<2**32
            or type(p["learning_rate"]) not in (int,float) or not math.isfinite(p["learning_rate"]) or p["learning_rate"]<=0
            or type(p["prefetch_depth"]) is not int or not 0<=p["prefetch_depth"]<=8
            or type(p["async_copy"]) is not bool or p["async_copy"] and p["device"]!="cuda"):
        raise ValueError("explicit bounded synthetic benchmark policy required")
    if p["compile"]!="none" and p["world_size"]!=1:
        raise ValueError("compile contrast is single-rank only in this benchmark")
    if p["scaling"]=="strong" and p["batch"]%p["world_size"]:
        raise ValueError("global batch must divide world size")
    local=p["batch"]//p["world_size"] if p["scaling"]=="strong" else p["batch"]
    if 12*local*math.prod(p["patch_size"])>p["max_host_batch_bytes"]:
        raise ValueError("host batch exceeds declared budget")
    return local


def _batch(p,step,rank,local):
    """Strong scaling uses exactly the same global sample IDs per step."""
    global_batch=local*p["world_size"]
    shape=tuple(p["patch_size"])
    x=np.empty((local,1,*shape),np.float32)
    y=np.empty((local,*shape),np.int64)
    for i in range(local):
        sample=step*global_batch+rank*local+i
        rng=np.random.default_rng(np.random.SeedSequence([p["seed"],sample]))
        x[i,0]=rng.standard_normal(shape,dtype=np.float32)
        y[i]=rng.integers(0,7,size=shape,dtype=np.int64)
    return x,y


def _sync(device,world):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    if world>1:
        dist.barrier()


def _hardware(device):
    info={"torch":str(torch.__version__),"numpy":np.__version__,"python":sys.version.split()[0],
          "python_sha256":digest(sys.executable),"threads":torch.get_num_threads(),
          "cpu_machine":platform.machine(),"cpu_processor":platform.processor(),
          "device":device.type,"cuda_build":torch.version.cuda}
    if device.type=="cuda":
        prop=torch.cuda.get_device_properties(device)
        info.update(gpu_name=prop.name,gpu_capability=[prop.major,prop.minor],gpu_memory_bytes=prop.total_memory,
                    cudnn=torch.backends.cudnn.version())
    return info


def run(spec,destination):
    spec_sha=digest(spec); p=_read(spec); local=_policy(p)
    if Path(destination).exists() or Path(destination).is_symlink():
        raise FileExistsError(destination)
    rank,world,device=hpc._rank_context({"world_size":p["world_size"],"device":p["device"],
                                        "precision":p["precision"],"timeout_s":600})
    try:
        torch.manual_seed(p["seed"])
        student=DissectionNet(p["channels"]).to(device)
        core=student if p["compile"]=="none" else torch.compile(student,backend=p["compile"],fullgraph=True)
        model=DDP(core,device_ids=[device.index] if device.type=="cuda" else None,broadcast_buffers=False) if world>1 else core
        opt=torch.optim.AdamW(model.parameters(),lr=p["learning_rate"])
        scaler=torch.amp.GradScaler("cuda",enabled=p["precision"]=="fp16")
        ex=torch.ones((local,7),dtype=torch.bool,device=device)
        def phase(start,count):
            total=0.
            with ordered_batches(range(start,start+count),lambda step:_batch(p,step,rank,local),
                                 depth=p["prefetch_depth"],max_batch_bytes=p["max_host_batch_bytes"],
                                 pin=p["async_copy"]) as batches:
                for x,y in device_batches(batches,device,async_copy=p["async_copy"]):
                    opt.zero_grad(set_to_none=True)
                    with hpc._autocast(device,p["precision"]):
                        z=model(x)
                    # All ranks have the same number of voxels; CE averages
                    # globally with ordinary DDP gradient averaging.
                    loss=partial_loss(z.float(),y,ex,dice_weight=0.,thin_weight=0.)
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite benchmark loss")
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    flag=torch.tensor(int(all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters())),
                                      device=device)
                    if world>1:
                        dist.all_reduce(flag,op=dist.ReduceOp.MIN)
                    if not int(flag):
                        raise ValueError("nonfinite gradient; no skipped step")
                    scaler.step(opt); scaler.update()
                    total+=float(loss.detach())
            if any(not torch.isfinite(v).all() for v in student.parameters()):
                raise ValueError("nonfinite benchmark weights")
            return total/count
        _sync(device,world)
        begin=time.perf_counter()
        phase(0,p["warmup_steps"])
        _sync(device,world)
        warm=time.perf_counter()-begin
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _sync(device,world)
        begin=time.perf_counter()
        loss=phase(p["warmup_steps"],p["measured_steps"])
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-begin
        if not math.isfinite(elapsed) or elapsed<=0:
            raise ValueError("invalid measured elapsed time")
        row={"rank":rank,"elapsed_s":elapsed,"warmup_s":warm,"mean_loss":loss,
             "hardware":_hardware(device),
             "peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
             "peak_reserved_bytes":torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None}
        rows=[row] if world==1 else [None]*world
        if world>1:
            dist.all_gather_object(rows,row)
        if rank!=0:
            return None
        if digest(spec)!=spec_sha:
            raise ValueError("benchmark policy changed")
        wall=max(r["elapsed_s"] for r in rows)
        samples=local*world*p["measured_steps"]
        result={"schema":SCHEMA+".result","spec_sha256":spec_sha,"policy":p,
                "code_sha256":{k:digest(Path(__file__).parent/k) for k in CODE},
                "ranks":rows,"local_batch":local,"global_batch":local*world,
                "measured_samples":samples,"measured_voxels":samples*math.prod(p["patch_size"]),
                "elapsed_s":wall,"samples_per_s":samples/wall,"step_s":wall/p["measured_steps"],
                "scope":"measured synthetic training microbenchmark; not full HPC pipeline, patient training or medical accuracy"}
        return {"result_sha256":archive_pair(destination,result),**result}
    finally:
        if world>1 and dist.is_initialized():
            dist.destroy_process_group()


def compare(entries):
    """Compare externally pinned receipts, with no benchmark rerun."""
    if not isinstance(entries,list) or len(entries)<2:
        raise ValueError("at least two pinned benchmark receipts required")
    rows=[]
    for entry in entries:
        if set(entry)!={"path","sha256"} or digest(entry["path"])!=entry["sha256"]:
            raise ValueError("benchmark receipt identity differs")
        r=_read(entry["path"]); p=r["policy"]; local=_policy(p)
        if (r["schema"]!=SCHEMA+".result" or r["global_batch"]!=local*p["world_size"]
                or r["local_batch"]!=local or r["measured_samples"]!=r["global_batch"]*p["measured_steps"]
                or len(r["ranks"])!=p["world_size"] or sorted(q["rank"] for q in r["ranks"])!=list(range(p["world_size"]))
                or any(not math.isfinite(q["elapsed_s"]) or q["elapsed_s"]<=0 for q in r["ranks"])
                or r["elapsed_s"]!=max(q["elapsed_s"] for q in r["ranks"])
                or not math.isclose(r["samples_per_s"],r["measured_samples"]/r["elapsed_s"],rel_tol=1e-12)
                or not math.isclose(r["step_s"],r["elapsed_s"]/p["measured_steps"],rel_tol=1e-12)):
            raise ValueError("inconsistent measured benchmark receipt")
        rows.append(r)
    rows.sort(key=lambda r:r["policy"]["world_size"])
    base=rows[0]; policy=base["policy"]
    if policy["world_size"]!=1 or len({r["policy"]["world_size"] for r in rows})!=len(rows):
        raise ValueError("unique rank counts and one-rank baseline required")
    match={k:v for k,v in policy.items() if k!="world_size"}
    hw=base["ranks"][0]["hardware"]
    result=[]
    for r in rows:
        if ({k:v for k,v in r["policy"].items() if k!="world_size"}!=match
                or r["code_sha256"]!=base["code_sha256"] or any(q["hardware"]!=hw for q in r["ranks"])):
            raise ValueError("unmatched workload, code, precision or hardware")
        n=r["policy"]["world_size"]
        speed=r["samples_per_s"]/base["samples_per_s"]
        result.append({"world_size":n,"global_batch":r["global_batch"],"samples_per_s":r["samples_per_s"],
                       "step_s":r["step_s"],"throughput_speedup":speed,"scaling_efficiency":speed/n,
                       "max_rank_peak_allocated_bytes":max(q["peak_allocated_bytes"] for q in r["ranks"])
                       if policy["device"]=="cuda" else None})
    return {"schema":SCHEMA+".scaling","scaling":policy["scaling"],"measurements":result,
            "scope":"matched synthetic workload scaling; not end-to-end trainer or clinical performance"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("run"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("compare"); a.add_argument("entries"); a.add_argument("output")
    a=p.parse_args(argv)
    if a.command=="run":
        r=run(a.spec,a.output)
    else:
        r=compare(_read(a.entries))
        r={"result_sha256":archive_pair(a.output,r),**r}
    if r is not None:
        print(json.dumps(r,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
