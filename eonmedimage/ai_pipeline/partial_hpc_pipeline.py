"""HPC pipeline v2: ordered prefetch, multinode DDP and activation recomputation.

Version-isolated continuation of partial_hpc v1. Shared immutable cache
and output filesystem required. No FSDP checkpoint conversion.
"""
import argparse
import copy
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import socket
import hashlib

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..exchange.bundle import digest,dump_json
from . import partial_cache as cache
from . import partial_resume as v2
from .distributed import partition_indices
from .prefetch import ordered_batches,device_batches
from torch.utils.checkpoint import checkpoint
from .geometry_loss import geometry_terms
from .partial_pseudo import pseudo_loss
from .partial_training import DissectionNet,PointwiseLoRA,configure_transfer,partial_loss,LABELS

SCHEMA="eonmedimage.ai.partial-hpc.v2"
CODE=tuple(sorted(set(v2.CODE)|{"partial_cache.py","partial_hpc.py","partial_hpc_pipeline.py","prefetch.py","distributed.py"}))


class RecomputeNet(DissectionNet):
    """Whole-model non-reentrant activation recomputation."""
    def forward(self,x):
        if self.training and torch.is_grad_enabled():
            return checkpoint(super().forward,x,use_reentrant=False,preserve_rng_state=True)
        return super().forward(x)


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _code():
    return {k:digest(Path(__file__).parent/k) for k in CODE}


def _policy(p):
    if not isinstance(p,dict) or set(p)!={"training","execution","cache","cache_sha256"}:
        raise ValueError("explicit HPC training policy required")
    b=v2._policy(p["training"])
    e=p["execution"]
    if (not isinstance(e,dict) or set(e)!={"device","world_size","precision","hard_pool","timeout_s",
                                          "nodes","ranks_per_node","prefetch_depth","async_copy",
                                          "max_host_batch_bytes","activation_checkpoint"}
            or e["device"] not in ("cpu","cuda") or e["precision"] not in ("fp32","bf16","fp16")
            or e["device"]=="cpu" and e["precision"]=="fp16"
            or type(e["world_size"]) is not int or not 1<=e["world_size"]<=32
            or any(type(e[k]) is not int or e[k]<1 for k in ("nodes","ranks_per_node","max_host_batch_bytes"))
            or e["nodes"]*e["ranks_per_node"]!=e["world_size"]
            or type(e["prefetch_depth"]) is not int or not 0<=e["prefetch_depth"]<=8
            or type(e["async_copy"]) is not bool or e["async_copy"] and e["device"]!="cuda"
            or type(e["activation_checkpoint"]) is not bool
            or type(e["hard_pool"]) is not int or not 1<=e["hard_pool"]<=8
            or type(e["timeout_s"]) is not int or not 60<=e["timeout_s"]<=86400
            or not isinstance(p["cache"],str) or not Path(p["cache"]).is_absolute()
            or not isinstance(p["cache_sha256"],str) or not re.fullmatch(r"[0-9a-f]{64}",p["cache_sha256"])):
        raise ValueError("invalid explicit device/precision/rank/cache policy")
    if 12*math.prod(b["patch_size"])*e["hard_pool"]>e["max_host_batch_bytes"]:
        raise ValueError("candidate batch exceeds host budget")
    return b,e


def _inputs(manifest,declaration,policy_path):
    paths={k:str(Path(v).absolute()) for k,v in (("dataset",manifest),("declaration",declaration),("policy",policy_path))}
    hashes={k:digest(v) for k,v in paths.items()}
    p=_read(paths["policy"]); b,e=_policy(p)
    doc,cases=cache.check(p["cache"],p["cache_sha256"],paths["dataset"],paths["declaration"],
                          max_case_voxels=b["max_case_voxels"])
    train=[c for c in cases if c.split=="train"]
    if len(train)%e["world_size"]:
        raise ValueError("training case count must divide world_size; no duplicate or dropped cases")
    if any(doc["positive_group_coverage"]["train"][k]<n for k,n in b["min_positive_train_groups"].items()):
        raise ValueError("insufficient positive training groups")
    ema=p["training"]["ema"]
    if ema and any(doc["positive_group_coverage"]["train"][k]<ema["min_positive_groups"]
                   for k,i in LABELS.items() if i in ema["classes"]):
        raise ValueError("EMA class lacks positive training groups")
    if any(any(a>b_ for a,b_ in zip(b["patch_size"],r["shape"])) for r in doc["cases"].values()):
        raise ValueError("patch does not fit every case")
    if any(digest(paths[k])!=h for k,h in hashes.items()):
        raise ValueError("frozen inputs changed")
    return {"schema":SCHEMA,"paths":paths,"input_sha256":hashes,"policy":p,
            "cache_sha256":p["cache_sha256"],"flags":doc["flags"],
            "positive_group_coverage":doc["positive_group_coverage"],"code_sha256":_code()}


def create(manifest,declaration,policy,destination):
    c=_inputs(manifest,declaration,policy)
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".partial-hpc-",dir=root.parent) as tmp:
        stage=Path(tmp)/"run"; stage.mkdir()
        dump_json(stage/"contract.json",c)
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        os.rename(stage,root)
    return {"state":"FROZEN_NOT_TRAINED","contract_sha256":digest(root/"contract.json")}


def _contract(root,sha):
    root=Path(root).absolute()
    if root.is_symlink() or digest(root/"contract.json")!=sha:
        raise ValueError("frozen contract identity differs")
    c=_read(root/"contract.json")
    if c["schema"]!=SCHEMA or c["code_sha256"]!=_code():
        raise ValueError("HPC implementation differs; use pinned version")
    return root,c


def _rank_context(e):
    world=e["world_size"]
    rank=int(os.environ.get("RANK","0")); actual=int(os.environ.get("WORLD_SIZE","1"))
    local=int(os.environ.get("LOCAL_RANK","0"))
    local_world=int(os.environ.get("LOCAL_WORLD_SIZE","1"))
    group=int(os.environ.get("GROUP_RANK","0"))
    if (actual!=world or not 0<=rank<world or local_world!=e["ranks_per_node"]
            or not 0<=local<local_world or group!=rank//local_world or local!=rank%local_world):
        raise ValueError("launch exact homogeneous node/rank layout with torchrun")
    if dist.is_initialized():
        raise ValueError("runner requires a fresh process group")
    if e["device"]=="cuda":
        if not torch.cuda.is_available() or local>=torch.cuda.device_count():
            raise RuntimeError("requested CUDA rank unavailable")
        torch.cuda.set_device(local); device=torch.device("cuda",local)
        if e["precision"]=="bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 unsupported; no fallback")
    else:
        device=torch.device("cpu")
    if world>1:
        dist.init_process_group("nccl" if device.type=="cuda" else "gloo",
                                init_method="env://",timeout=timedelta(seconds=e["timeout_s"]))
    return rank,world,device


def _layout(e,rank,world,device):
    """Check actual host grouping without persisting machine hostnames."""
    token=hashlib.sha256(socket.gethostname().encode()).hexdigest()
    row={"rank":rank,"host_token":token,"local_rank":int(os.environ.get("LOCAL_RANK","0"))}
    rows=[row] if world==1 else [None]*world
    if world>1:
        dist.all_gather_object(rows,row)
    groups={}
    for i,r in enumerate(rows):
        if r["rank"]!=i or r["local_rank"]!=i%e["ranks_per_node"]:
            raise ValueError("unexpected rank layout")
        groups.setdefault(i//e["ranks_per_node"],set()).add(r["host_token"])
    if len(groups)!=e["nodes"] or any(len(v)!=1 for v in groups.values()) or len(set.union(*groups.values()))!=e["nodes"]:
        raise ValueError("actual host grouping differs from frozen node layout")
    return [{"node":i//e["ranks_per_node"],"local_rank":i%e["ranks_per_node"]} for i in range(world)]


def _all_validate(world,fn):
    error=None
    try:
        fn()
    except Exception as exc:
        error=type(exc).__name__
    errors=[error] if world==1 else [None]*world
    if world>1:
        dist.all_gather_object(errors,error)
    if any(v is not None for v in errors):
        raise ValueError("one or more ranks failed shared-input validation: "+str(errors))


def _broadcast(value,world):
    if world==1:
        return value
    objects=[value]
    dist.broadcast_object_list(objects,src=0)
    return objects[0]


def _rank0(rank,world,fn):
    """Broadcast explicit rank-zero failure instead of waiting at a barrier."""
    if rank==0:
        try:
            packet={"ok":True,"value":fn()}
        except Exception as exc:
            if world==1:
                raise
            packet={"ok":False,"error":type(exc).__name__}
    else:
        packet=None
    packet=_broadcast(packet,world)
    if not packet["ok"]:
        raise RuntimeError("rank-zero operation failed: "+packet["error"])
    return packet["value"]


def _runtime(device,world):
    item={"torch":str(torch.__version__),"numpy":np.__version__,"python_sha256":digest(sys.executable),
          "threads":torch.get_num_threads(),"cuda_build":torch.version.cuda,
          "device_type":device.type,"device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
          "cuda_capability":list(torch.cuda.get_device_capability(device)) if device.type=="cuda" else None,
          "deterministic":True}
    rows=[item] if world==1 else [None]*world
    if world>1:
        dist.all_gather_object(rows,item)
    return rows


def _ledger(root,c,sha):
    rows=[]; parent=None
    runtime=root/"runtime.json"
    paths=sorted(p for p in root.iterdir() if p.name.startswith("epoch-"))
    if len(paths)>c["policy"]["training"]["base"]["epochs"] or paths and not runtime.is_file():
        raise ValueError("invalid epoch budget or missing runtime")
    for i,p in enumerate(paths,1):
        if (p.name!=f"epoch-{i:06d}" or p.is_symlink() or not p.is_dir()
                or set(x.name for x in p.iterdir())!={"checkpoint.pt","receipt.json"}
                or any(x.is_symlink() for x in p.iterdir())):
            raise ValueError("invalid epoch directory")
        r=_read(p/"receipt.json")
        if (set(r)!={"schema","contract_sha256","runtime_sha256","parent_receipt_sha256","checkpoint_sha256","row"}
                or r["schema"]!=SCHEMA+".epoch" or r["contract_sha256"]!=sha or r["runtime_sha256"]!=digest(runtime)
                or r["parent_receipt_sha256"]!=parent or r["checkpoint_sha256"]!=digest(p/"checkpoint.pt")
                or r["row"]["epoch"]!=i):
            raise ValueError("epoch receipt identity differs")
        row=r["row"]
        if (set(row)!={"epoch","train_loss","validation_loss","optimizer_updates","informative_rank_patches","pseudo_accepted"}
                or not all(math.isfinite(row[k]) for k in ("train_loss","validation_loss"))
                or any(type(row[k]) is not int or row[k]<1 for k in ("optimizer_updates","informative_rank_patches"))
                or type(row["pseudo_accepted"]) is not int or row["pseudo_accepted"]<0):
            raise ValueError("invalid epoch metrics")
        rows.append(row); parent=digest(p/"receipt.json")
    return paths,rows,parent


def _checkpoint(path,sha,row,ema,runtime_sha):
    q=torch.load(path/"checkpoint.pt",map_location="cpu",weights_only=True)
    if (set(q)!={"schema","contract_sha256","runtime_sha256","row","student","teacher","optimizer","scaler"}
            or q["schema"]!=SCHEMA+".checkpoint" or q["contract_sha256"]!=sha
            or q["runtime_sha256"]!=runtime_sha or q["row"]!=row
            or (q["teacher"] is None)!=(ema is None)):
        raise ValueError("checkpoint contents differ")
    return q


def _publish(root,sha,row,parent,student,teacher,opt,scaler):
    runtime_sha=digest(root/"runtime.json")
    dest=root/f"epoch-{row['epoch']:06d}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(prefix=".epoch-hpc-",dir=root) as tmp:
        stage=Path(tmp)/"epoch"; stage.mkdir()
        with (stage/"checkpoint.pt").open("xb") as f:
            torch.save({"schema":SCHEMA+".checkpoint","contract_sha256":sha,"runtime_sha256":runtime_sha,
                        "row":row,"student":v2._cpu_state(student),
                        "teacher":None if teacher is None else v2._cpu_state(teacher),
                        "optimizer":opt.state_dict(),"scaler":scaler.state_dict()},f)
            f.flush(); os.fsync(f.fileno())
        dump_json(stage/"receipt.json",{"schema":SCHEMA+".epoch","contract_sha256":sha,
                  "runtime_sha256":runtime_sha,"parent_receipt_sha256":parent,
                  "checkpoint_sha256":digest(stage/"checkpoint.pt"),"row":row})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        os.rename(stage,dest)
    return digest(dest/"receipt.json")


def _export(root,c,sha,paths,rows,*,create):
    p=c["policy"]["training"]["base"]
    if len(rows)!=p["epochs"]:
        raise ValueError("incomplete frozen epoch budget")
    best=min(range(len(rows)),key=lambda i:rows[i]["validation_loss"])
    with torch.random.fork_rng(devices=[]):
        model=DissectionNet(p["channels"])
        t=p["transfer"]
        if t["mode"]=="lora":
            model.encoder["fuse"][0]=PointwiseLoRA(model.encoder["fuse"][0],t["rank"],t["alpha"])
        s=_checkpoint(paths[best],sha,rows[best],c["policy"]["training"]["ema"],digest(root/"runtime.json"))
        model.load_state_dict(s["student"],strict=True)
        if t["mode"]=="lora":
            model.encoder["fuse"][0]=model.encoder["fuse"][0].merged()
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError("nonfinite final export")
    dest=root/"final"
    def record(assets):
        return {"schema":SCHEMA+".final","state":"TRAINED_DEVELOPMENT_NOT_HELD_OUT_QUALIFIED",
                "contract_sha256":sha,"runtime_sha256":digest(root/"runtime.json"),"input_sha256":c["input_sha256"],
                "code_sha256":c["code_sha256"],"policy":p,"hpc_policy":c["policy"],
                "history":rows,"best_epoch":best+1,"best_validation_loss":rows[best]["validation_loss"],
                "last_receipt_sha256":digest(paths[-1]/"receipt.json"),"assets":assets}
    if dest.exists() or dest.is_symlink():
        if dest.is_symlink() or set(p_.name for p_ in dest.iterdir())!={"receipt.json","model.pt","encoder.pt"} or any(p_.is_symlink() for p_ in dest.iterdir()):
            raise ValueError("invalid final directory")
        r=record({k:digest(dest/k) for k in ("model.pt","encoder.pt")})
        if _read(dest/"receipt.json")!=r:
            raise ValueError("final receipt differs")
        for k,expected in (("model.pt",model.state_dict()),("encoder.pt",model.encoder.state_dict())):
            actual=torch.load(dest/k,map_location="cpu",weights_only=True)
            if set(actual)!=set(expected) or any(not torch.equal(actual[n],v) for n,v in expected.items()):
                raise ValueError("final tensors differ from selected epoch")
        return r
    if not create:
        raise ValueError("missing existing final export")
    with tempfile.TemporaryDirectory(prefix=".final-hpc-",dir=root) as tmp:
        stage=Path(tmp)/"final"; stage.mkdir()
        torch.save(model.state_dict(),stage/"model.pt")
        torch.save(model.encoder.state_dict(),stage/"encoder.pt")
        r=record({k:digest(stage/k) for k in ("model.pt","encoder.pt")})
        dump_json(stage/"receipt.json",r)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        os.rename(stage,dest)
    return r


def verify_final(root,sha):
    root,c=_contract(root,sha)
    if (root/"RUNNING.lock").exists() or (root/"RUNNING.lock").is_symlink():
        raise ValueError("workspace locked")
    paths,rows,_=_ledger(root,c,sha)
    return _export(root,c,sha,paths,rows,create=False)


def status(root,sha):
    root,c=_contract(root,sha)
    paths,rows,parent=_ledger(root,c,sha)
    locked=(root/"RUNNING.lock").exists() or (root/"RUNNING.lock").is_symlink()
    if locked:
        state="LOCKED_INSPECT_LOCAL_PROCESS"
    elif (root/"final").exists() or (root/"final").is_symlink():
        _export(root,c,sha,paths,rows,create=False); state="DEVELOPMENT_EXPORT_CHECKED"
    else:
        state="PARTIAL_OR_FROZEN"
    return {"state":state,"epochs_completed":len(rows),"history":rows,"last_receipt_sha256":parent}


def _autocast(device,precision):
    return torch.autocast(device_type=device.type,enabled=precision!="fp32",
                          dtype=torch.bfloat16 if precision=="bf16" else torch.float16)


def _pick(model,xs,ys,ex):
    if len(xs)==1:
        return xs,ys,bool(ys.any() or ex[:,1:].any())
    best=None; score=-math.inf
    with torch.no_grad():
        for i in range(len(xs)):
            x,y=xs[i:i+1],ys[i:i+1]
            active=bool(y.any() or ex[:,1:].any())
            if not active:
                if best is None:
                    best=(x,y,False)
                continue
            value=float(partial_loss(model(x).float(),y,ex,dice_weight=0.,thin_weight=0.))
            if value>score:
                best=(x,y,True); score=value
    return best


def _pool(source,n):
    pairs=[next(source) for _ in range(n)]
    return (np.ascontiguousarray(np.concatenate([v[0] for v in pairs])),
            np.ascontiguousarray(np.concatenate([v[1] for v in pairs])))


def run(root,sha,*,max_epochs):
    if type(max_epochs) is not int or max_epochs<1:
        raise ValueError("positive invocation epoch budget required")
    root,c=_contract(root,sha)
    p,e=_policy(c["policy"]); doc=c["policy"]["training"]
    rank,world,device=_rank_context(e)
    lock=root/"RUNNING.lock"; owned=False
    old=torch.are_deterministic_algorithms_enabled()
    try:
        def acquire():
            nonlocal owned
            with lock.open("x") as f:
                f.write(str(os.getpid()))
            owned=True
        layout=_layout(e,rank,world,device)
        _rank0(rank,world,acquire)
        paths,rows,parent=_ledger(root,c,sha)
        if len(rows)==p["epochs"]:
            r=_rank0(rank,world,lambda:_export(root,c,sha,paths,rows,create=True))
            return {"state":"DEVELOPMENT_EXPORT_CHECKED","epochs_completed":len(rows),"receipt":r}
        def validate():
            if _inputs(c["paths"]["dataset"],c["paths"]["declaration"],c["paths"]["policy"])!=c:
                raise ValueError("source, cache or policy changed")
        _all_validate(world,validate)
        runtime=_runtime(device,world)
        runtime=[{**r,**layout[i]} for i,r in enumerate(runtime)]
        def freeze_runtime():
            f=root/"runtime.json"
            if f.exists() or f.is_symlink():
                if _read(f)!=runtime:
                    raise ValueError("rank runtime changed")
            else:
                with f.open("x",encoding="utf-8") as s:
                    json.dump(runtime,s,sort_keys=True,allow_nan=False)
            return digest(f)
        runtime_sha=_rank0(rank,world,freeze_runtime)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(p["seed"])
        student=(RecomputeNet if e["activation_checkpoint"] else DissectionNet)(p["channels"])
        configure_transfer(student,p["transfer"])
        student.to(device)
        ddp=DDP(student,device_ids=[device.index] if device.type=="cuda" else None,broadcast_buffers=False) if world>1 else student
        ema=doc["ema"]
        teacher=copy.deepcopy(student).requires_grad_(False).eval() if ema else None
        opt=torch.optim.AdamW([v for v in student.parameters() if v.requires_grad],lr=p["learning_rate"])
        scaler=torch.amp.GradScaler("cuda",enabled=e["precision"]=="fp16")
        if paths:
            q=_checkpoint(paths[-1],sha,rows[-1],ema,runtime_sha)
            student.load_state_dict(q["student"],strict=True)
            opt.load_state_dict(q["optimizer"]); scaler.load_state_dict(q["scaler"])
            if teacher is not None:
                teacher.load_state_dict(q["teacher"],strict=True)
        cache_root=Path(c["policy"]["cache"]); cache_doc=_read(cache_root/"manifest.json")
        items={k:cache.Cached(cache_root,k,v) for k,v in cache_doc["cases"].items()}
        train=[k for k,v in cache_doc["cases"].items() if v["split"]=="train"]
        val=[k for k,v in cache_doc["cases"].items() if v["split"]=="validation"]
        patch={**p,"loss":{"kind":"ce"},"foreground_sampling":"class"}
        for epoch in range(len(rows)+1,min(p["epochs"],len(rows)+max_epochs)+1):
            seed=(p["seed"]+epoch+rank*1000003)%2**32
            torch.manual_seed(seed)
            if device.type=="cuda":
                torch.cuda.manual_seed_all(seed)
            indices=(partition_indices(len(train),world,rank,seed=p["seed"],epoch=epoch) if world>1 else
                     np.random.default_rng(np.random.SeedSequence([p["seed"],epoch])).permutation(len(train)).tolist())
            totals=torch.zeros(3,dtype=torch.float64,device=device); updates=0
            student.train()
            for idx in indices:
                key=train[idx]; item=items[key]
                ex=torch.tensor([c["flags"][key]],dtype=torch.bool,device=device)
                rng=np.random.default_rng(np.random.SeedSequence([p["seed"],epoch,idx]))
                source=iter(item.patches({**patch,"patches_per_case":p["patches_per_case"]*e["hard_pool"]},rng,validation=False))
                with ordered_batches(range(p["patches_per_case"]),
                                     lambda _:_pool(source,e["hard_pool"]),
                                     depth=e["prefetch_depth"],max_batch_bytes=e["max_host_batch_bytes"],
                                     pin=e["async_copy"]) as batches:
                    for xs,ys in device_batches(batches,device,async_copy=e["async_copy"]):
                        x,y,active=_pick(student,xs,ys,ex)
                        count=torch.tensor(int(active),device=device)
                        if world>1:
                            dist.all_reduce(count)
                        if not int(count):
                            continue
                        opt.zero_grad(set_to_none=True)
                        with _autocast(device,e["precision"]):
                            z=ddp(v2._augment(x,doc["augmentation"]))
                        z=z.float()
                        accepted=0
                        if active:
                            if ema and epoch>ema["warmup_epochs"]:
                                q=v2._teacher_logits(teacher,x,ema["classes"])
                                loss,detail=pseudo_loss(z,q,y,ex,thresholds=ema["thresholds"],min_margin=ema["min_margin"],
                                                         consistency_weight=ema["consistency_weight"],dice_weight=p["dice_weight"],thin_weight=p["thin_weight"])
                                accepted=detail["accepted_voxels"]
                            else:
                                loss=partial_loss(z,y,ex,dice_weight=p["dice_weight"],thin_weight=p["thin_weight"])
                            g=doc["geometry"]
                            if g["volume_weight"] or g["interface_weight"]:
                                v,a,_=geometry_terms(z,y,ex,[item.spatial.spacing.tolist()])
                                loss=loss+g["volume_weight"]*v+g["interface_weight"]*a
                        else:
                            loss=z.sum()*0.
                        flag=torch.tensor(int(torch.isfinite(loss)),device=device)
                        if world>1:
                            dist.all_reduce(flag,op=dist.ReduceOp.MIN)
                        if not int(flag):
                            raise ValueError("nonfinite rank loss")
                        # DDP averages rank gradients; normalize by active ranks.
                        scaler.scale(loss*(world/int(count))).backward()
                        scaler.unscale_(opt)
                        flag=torch.tensor(int(all(v.grad is None or torch.isfinite(v.grad).all() for v in student.parameters())),device=device)
                        if world>1:
                            dist.all_reduce(flag,op=dist.ReduceOp.MIN)
                        if not int(flag):
                            raise ValueError("nonfinite distributed gradient; no silent step skipping")
                        scaler.step(opt); scaler.update()
                        flag=torch.tensor(int(all(torch.isfinite(v).all() for v in student.parameters())),device=device)
                        if world>1:
                            dist.all_reduce(flag,op=dist.ReduceOp.MIN)
                        if not int(flag):
                            raise ValueError("nonfinite distributed updated weights")
                        if teacher is not None:
                            with torch.no_grad():
                                for a,b in zip(teacher.parameters(),student.parameters()):
                                    a.mul_(ema["decay"]).add_(b,alpha=1-ema["decay"])
                                for a,b in zip(teacher.buffers(),student.buffers()):
                                    a.copy_(b)
                        totals+=torch.tensor([float(loss.detach()),int(active),accepted],dtype=torch.float64,device=device)
                        updates+=1
            if world>1:
                dist.all_reduce(totals)
            if not updates or not int(totals[1]):
                raise ValueError("no informative rank patches")
            def validation():
                student.eval(); scores=[]
                with torch.no_grad():
                    for i,key in enumerate(val):
                        ex=torch.tensor([c["flags"][key]],dtype=torch.bool,device=device)
                        rng=np.random.default_rng(np.random.SeedSequence([p["seed"],0,i]))
                        for a,b in items[key].patches(patch,rng,validation=True):
                            if not b.any() and not ex[:,1:].any():
                                continue
                            x,y=torch.from_numpy(a).to(device),torch.from_numpy(b).to(device)
                            scores.append(float(partial_loss(student(x),y,ex,dice_weight=0.,thin_weight=0.)))
                if not scores or not np.isfinite(scores).all():
                    raise ValueError("invalid validation")
                return float(np.mean(scores))
            va=_rank0(rank,world,validation)
            row={"epoch":epoch,"train_loss":float(totals[0]/totals[1]),"validation_loss":va,
                 "optimizer_updates":updates,"informative_rank_patches":int(totals[1]),"pseudo_accepted":int(totals[2])}
            def check_inputs():
                if any(digest(c["paths"][k])!=h for k,h in c["input_sha256"].items()) or _code()!=c["code_sha256"]:
                    raise ValueError("frozen code or input manifests changed")
                if digest(Path(c["policy"]["cache"])/"manifest.json")!=c["cache_sha256"]:
                    raise ValueError("cache manifest changed")
            _all_validate(world,check_inputs)
            parent=_rank0(rank,world,lambda:_publish(root,sha,row,parent,student,teacher,opt,scaler))
            paths.append(root/f"epoch-{epoch:06d}"); rows.append(row)
        if len(rows)==p["epochs"]:
            r=_rank0(rank,world,lambda:_export(root,c,sha,paths,rows,create=True))
            return {"state":"DEVELOPMENT_EXPORT_CHECKED","epochs_completed":len(rows),"receipt":r}
        return {"state":"EPOCH_BUDGET_REACHED","epochs_completed":len(rows),"last_receipt_sha256":parent}
    finally:
        torch.use_deterministic_algorithms(old)
        if owned:
            lock.unlink(missing_ok=True)
        if world>1 and dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__); sub=q.add_subparsers(dest="command",required=True)
    a=sub.add_parser("cache"); a.add_argument("manifest"); a.add_argument("declaration"); a.add_argument("output")
    a.add_argument("--max-bytes",type=int,required=True); a.add_argument("--max-case-voxels",type=int,required=True)
    a=sub.add_parser("init"); a.add_argument("manifest"); a.add_argument("declaration"); a.add_argument("policy"); a.add_argument("output")
    for k in ("run","status"):
        a=sub.add_parser(k); a.add_argument("root"); a.add_argument("sha256")
        if k=="run": a.add_argument("--max-epochs",type=int,required=True)
    a=q.parse_args(argv)
    if a.command=="cache": r=cache.build(a.manifest,a.declaration,a.output,max_bytes=a.max_bytes,max_case_voxels=a.max_case_voxels)
    elif a.command=="init": r=create(a.manifest,a.declaration,a.policy,a.output)
    elif a.command=="run": r=run(a.root,a.sha256,max_epochs=a.max_epochs)
    else: r=status(a.root,a.sha256)
    if int(os.environ.get("RANK","0"))==0:
        print(json.dumps(r,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
