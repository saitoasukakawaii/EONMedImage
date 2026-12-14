"""Measured collective transport microbenchmark, independent of medical data.

Synchronous, correctness-checked all-reduce, all-gather and reduce-scatter.
The timings are not estimates of exposed communication in DDP/FSDP training.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from ..exchange.bundle import digest
from .native_pair import archive_pair,verify_archive

SCHEMA="eonmedimage.ai.collective-transport.v1"
OPS=("all_reduce","all_gather","reduce_scatter")


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _policy(p):
    fields={"schema","device","nodes","ranks_per_node","world_size","dtype",
            "operations","payload_elements","warmup","repeats","max_buffer_bytes","timeout_s"}
    if (not isinstance(p,dict) or set(p)!=fields or p["schema"]!=SCHEMA
            or p["device"] not in ("cpu","cuda") or p["dtype"] not in ("fp32","fp16","bf16")
            or p["device"]=="cpu" and p["dtype"]!="fp32"
            or any(type(p[k]) is not int or p[k]<1 for k in (
                "nodes","ranks_per_node","world_size","warmup","repeats","max_buffer_bytes","timeout_s"))
            or not 2<=p["world_size"]<=32 or p["nodes"]*p["ranks_per_node"]!=p["world_size"]
            or p["warmup"]>100 or not 3<=p["repeats"]<=200 or not 60<=p["timeout_s"]<=3600
            or not isinstance(p["operations"],list) or not p["operations"]
            or any(k not in OPS for k in p["operations"]) or len(set(p["operations"]))!=len(p["operations"])
            or p["device"]=="cpu" and "reduce_scatter" in p["operations"]
            or not isinstance(p["payload_elements"],list) or not 1<=len(p["payload_elements"])<=12
            or any(type(v) is not int or not 1<=v<=2**27 for v in p["payload_elements"])
            or len(set(p["payload_elements"]))!=len(p["payload_elements"])):
        raise ValueError("explicit bounded collective benchmark policy required")
    # Payload is one local chunk. Conservative buffer budget includes
    # a full input/output and reference workspace; not allocator overhead.
    width=4 if p["dtype"]=="fp32" else 2
    if max(p["payload_elements"])*width*(p["world_size"]+3)>p["max_buffer_bytes"]:
        raise ValueError("collective buffer budget exceeded")
    return width


def _stats(samples,p,op,n):
    """Reduce max-rank wall latencies and recompute bandwidth arithmetic."""
    x=np.asarray(samples,dtype=float)
    if x.shape!=(p["world_size"],p["repeats"]) or not np.isfinite(x).all() or np.any(x<=0):
        raise ValueError("complete finite positive rank measurements required")
    wall=x.max(axis=0)
    median=float(np.median(wall))
    p95=float(np.quantile(wall,.95))
    width=4 if p["dtype"]=="fp32" else 2
    local=n*width; world=p["world_size"]
    logical=local if op=="all_reduce" else local*world
    factor=2*(world-1)/world if op=="all_reduce" else (world-1)/world
    return {"local_chunk_bytes":local,"logical_collective_bytes":logical,
            "median_max_rank_s":median,"p95_max_rank_s":p95,
            "min_max_rank_s":float(wall.min()),
            "logical_gb_s":logical/median/1e9,
            "conventional_bus_gb_s":logical*factor/median/1e9}


def _one(p,op,n,rank,device):
    import torch
    import torch.distributed as dist
    world=p["world_size"]
    dtype={"fp32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}[p["dtype"]]
    # Keep expected integer sums exactly representable even in BF16.
    value=rank%4+1
    expected=sum(k%4+1 for k in range(world))
    if op=="all_reduce":
        x=torch.empty(n,device=device,dtype=dtype); y=x
    elif op=="all_gather":
        x=torch.empty(n,device=device,dtype=dtype)
        y=torch.empty(world*n,device=device,dtype=dtype)
    else:
        x=torch.empty(world*n,device=device,dtype=dtype)
        y=torch.empty(n,device=device,dtype=dtype)
    def sync():
        if device.type=="cuda":
            torch.cuda.synchronize(device)
    measured=[]
    for k in range(p["warmup"]+p["repeats"]):
        x.fill_(value)
        sync()
        dist.barrier()
        sync()
        start=time.perf_counter()
        if op=="all_reduce":
            dist.all_reduce(x)
        elif op=="all_gather":
            dist.all_gather_into_tensor(y,x)
        else:
            dist.reduce_scatter_tensor(y,x)
        sync()
        elapsed=time.perf_counter()-start
        if op=="all_gather":
            good=all(bool(torch.all(y[j*n:(j+1)*n]==j%4+1)) for j in range(world))
        else:
            good=bool(torch.all(y==expected))
        flag=torch.tensor(int(good),device=device)
        dist.all_reduce(flag,op=dist.ReduceOp.MIN)
        if not int(flag):
            raise ValueError("collective numerical correctness failed")
        if k>=p["warmup"]: measured.append(elapsed)
    rows=[None]*world
    dist.all_gather_object(rows,measured)
    return {"operation":op,"local_elements":n,"rank_seconds":rows,**_stats(rows,p,op,n),
            "all_iterations_correct":True}


def run(spec,output):
    import torch
    import torch.distributed as dist
    from . import partial_hpc_pipeline as hp
    p=_read(spec); _policy(p); sha=digest(spec)
    if Path(output).exists() or Path(output).is_symlink(): raise FileExistsError(output)
    e={**p,"precision":p["dtype"]}
    rank,world,device=hp._rank_context(e)
    try:
        layout=hp._layout(e,rank,world,device)
        runtime=[{**v,**layout[i],"rank":i} for i,v in enumerate(hp._runtime(device,world))]
        rows=[]
        for op in p["operations"]:
            for n in p["payload_elements"]:
                rows.append(_one(p,op,n,rank,device))
        def publish():
            if digest(spec)!=sha: raise ValueError("benchmark spec changed")
            result={"schema":SCHEMA+".result","spec_sha256":sha,"policy":p,"runtime":runtime,
                    "implementation_sha256":digest(Path(__file__)),"measurements":rows,
                    "scope":"measured synchronized collective latency; conventional bus bandwidth is a normalization, not link utilization or training overlap"}
            return {"result_sha256":archive_pair(output,result),**result}
        return hp._rank0(rank,world,publish)
    finally:
        if dist.is_initialized(): dist.destroy_process_group()


def verify(spec,output,sha):
    p=_read(spec); _policy(p)
    if digest(output)!=sha: raise ValueError("pinned measurement receipt differs")
    r=_read(output)
    if (r["schema"]!=SCHEMA+".result" or r["policy"]!=p or r["spec_sha256"]!=digest(spec)
            or r["implementation_sha256"]!=digest(Path(__file__))
            or [q["rank"] for q in r["runtime"]]!=list(range(p["world_size"]))
            or [(q["node"],q["local_rank"]) for q in r["runtime"]]!=[
                (i//p["ranks_per_node"],i%p["ranks_per_node"]) for i in range(p["world_size"])]
            or any(q["device_type"]!=p["device"] for q in r["runtime"])):
        raise ValueError("measurement runtime or policy differs")
    expected=[(op,n) for op in p["operations"] for n in p["payload_elements"]]
    if [(v["operation"],v["local_elements"]) for v in r["measurements"]]!=expected:
        raise ValueError("incomplete measurement grid")
    for v in r["measurements"]:
        calc=_stats(v["rank_seconds"],p,v["operation"],v["local_elements"])
        if any(v[k]!=q for k,q in calc.items()) or v["all_iterations_correct"] is not True:
            raise ValueError("measurement arithmetic or correctness gate differs")
    return {"result_sha256":sha,**r}


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__)
    sub=q.add_subparsers(dest="command",required=True)
    for cmd in ("run","verify"):
        a=sub.add_parser(cmd); a.add_argument("spec"); a.add_argument("output")
        if cmd=="verify": a.add_argument("sha256")
    a=q.parse_args(argv)
    r=run(a.spec,a.output) if a.command=="run" else verify(a.spec,a.output,a.sha256)
    if int(os.environ.get("RANK","0"))==0: print(json.dumps(r,allow_nan=False))
    return 0


if __name__=="__main__": raise SystemExit(main())
