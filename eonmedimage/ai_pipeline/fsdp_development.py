"""Restricted FSDP2/DCP development trainer with matched DDP control.

Uses the frozen HPC v2 cache and model policy, but a separate checkpoint
contract. FP32, scratch/full encoder, one patch per forward. No EMA,
LoRA, AMP, activation recompute or hard mining in this first FSDP path.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (get_state_dict,set_state_dict,
    get_model_state_dict,StateDictOptions)
from torch.distributed.tensor import DTensor

from ..exchange.bundle import digest,dump_json
from . import partial_hpc_pipeline as hp
from . import partial_cache as cache
from .partial_training import DissectionNet,configure_transfer,partial_loss
from .geometry_loss import geometry_terms
from .distributed import partition_indices
from .shard_replay import _signature,_shard_counts,_files

SCHEMA="eonmedimage.ai.fsdp-development.v1"


def _code():
    return {**hp._code(),**{k:digest(Path(__file__).parent/k) for k in (
        "fsdp_development.py","shard_replay.py")}}


def _read(p):
    return hp._read(p)


def _source(spec):
    sha=digest(spec); d=_read(spec)
    if (set(d)!={"schema","source","contract_sha256","mode"} or d["schema"]!=SCHEMA
            or d["mode"] not in ("ddp","fsdp2")):
        raise ValueError("explicit frozen HPC source and parallel mode required")
    source,c=hp._contract(d["source"],d["contract_sha256"])
    b,e=hp._policy(c["policy"])
    t=c["policy"]["training"]
    if (e["precision"]!="fp32" or e["hard_pool"]!=1 or e["activation_checkpoint"]
            or t["ema"] is not None or b["transfer"]["mode"] not in ("scratch","full")
            or e["world_size"]<2 or d["mode"]=="fsdp2" and e["device"]!="cuda"):
        raise ValueError("restricted FP32 distributed policy; FSDP2 requires CUDA")
    if hp._inputs(c["paths"]["dataset"],c["paths"]["declaration"],c["paths"]["policy"])!=c:
        raise ValueError("source policy/cache differs")
    if digest(spec)!=sha:
        raise ValueError("study specification changed")
    return d,c,{"schema":SCHEMA+".contract","spec":str(Path(spec).absolute()),
                "spec_sha256":sha,"source_contract":c,"mode":d["mode"],"code":_code()}


def create(spec,destination):
    _,_,c=_source(spec)
    root=Path(destination).absolute()
    source=Path(_read(spec)["source"]).resolve()
    if root.exists() or root.is_symlink() or root.resolve().is_relative_to(source) or source.is_relative_to(root.resolve()):
        raise ValueError("new separate FSDP workspace required")
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fsdp-dev-",dir=root.parent) as tmp:
        stage=Path(tmp)/"run"; stage.mkdir(); dump_json(stage/"contract.json",c)
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    return {"state":"FROZEN_NOT_TRAINED","contract_sha256":digest(root/"contract.json")}


def _contract(root,sha):
    root=Path(root).absolute()
    if root.is_symlink() or digest(root/"contract.json")!=sha:
        raise ValueError("FSDP contract identity differs")
    c=_read(root/"contract.json")
    if c["schema"]!=SCHEMA+".contract" or c["code"]!=_code():
        raise ValueError("FSDP implementation differs; use pinned code")
    return root,c


def _ledger(root,c,sha):
    paths=sorted(p for p in root.iterdir() if p.name.startswith("epoch-"))
    rows=[]; prev=None
    max_epochs=c["source_contract"]["policy"]["training"]["base"]["epochs"]
    if len(paths)>max_epochs: raise ValueError("epoch budget exceeded")
    for i,p in enumerate(paths,1):
        if p.name!=f"epoch-{i:06d}" or p.is_symlink() or set(x.name for x in p.iterdir())!={"dcp","model.pt","receipt.json"}:
            raise ValueError("incomplete epoch directory")
        r=_read(p/"receipt.json")
        if (set(r)!={"schema","contract_sha256","runtime_sha256","parent","dcp_files","model_sha256","row"}
                or r["schema"]!=SCHEMA+".epoch" or r["contract_sha256"]!=sha
                or r["runtime_sha256"]!=digest(root/"runtime.json") or r["parent"]!=prev
                or r["dcp_files"]!=_files(p/"dcp") or r["model_sha256"]!=digest(p/"model.pt")
                or (p/"model.pt").is_symlink() or r["row"]["epoch"]!=i):
            raise ValueError("epoch shard or model identity differs")
        row=r["row"]
        if (not all(math.isfinite(row[k]) for k in ("train_loss","validation_loss","elapsed_s"))
                or row["elapsed_s"]<=0 or type(row["updates"]) is not int or row["updates"]<1
                or len(row["ranks"])!=c["source_contract"]["policy"]["execution"]["world_size"]):
            raise ValueError("invalid measured epoch record")
        rows.append(row); prev=digest(p/"receipt.json")
    return paths,rows,prev


def _best(root,c,sha,paths,rows,*,publish):
    budget=c["source_contract"]["policy"]["training"]["base"]["epochs"]
    if len(rows)!=budget: raise ValueError("incomplete training budget")
    index=min(range(len(rows)),key=lambda i:rows[i]["validation_loss"])
    path=paths[index]/"model.pt"
    state=torch.load(path,map_location="cpu",weights_only=True)
    model=DissectionNet(c["source_contract"]["policy"]["training"]["base"]["channels"])
    model.load_state_dict(state,strict=True)
    if any(not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("nonfinite model export")
    result={"schema":SCHEMA+".final","contract_sha256":sha,"mode":c["mode"],
            "state":"TRAINED_DEVELOPMENT_NOT_HELD_OUT_QUALIFIED","best_epoch":index+1,
            "best_validation_ce":rows[index]["validation_loss"],
            "model_sha256":digest(path),"last_receipt_sha256":digest(paths[-1]/"receipt.json"),
            "history":rows,"scope":"DCP training and measured local execution only"}
    out=root/"final.json"
    if out.exists() or out.is_symlink():
        if _read(out)!=result: raise ValueError("final receipt differs")
    elif publish:
        from .native_pair import archive_pair
        archive_pair(out,result)
    else: raise ValueError("missing existing final receipt")
    return result


def status(root,sha):
    root,c=_contract(root,sha)
    paths,rows,_=_ledger(root,c,sha)
    if (root/"RUNNING.lock").exists():
        state="LOCKED"
    elif (root/"final.json").exists():
        _best(root,c,sha,paths,rows,publish=False)
        state="DEVELOPMENT_EXPORT_CHECKED"
    else:
        state="PARTIAL_OR_FROZEN"
    return {"state":state,"epochs_completed":len(rows),"history":rows}


def _sync(device):
    if device.type=="cuda": torch.cuda.synchronize(device)
    dist.barrier()


def _finite(x):
    if isinstance(x,DTensor): x=x.to_local()
    return bool(torch.isfinite(x).all())


def run(root,sha,*,max_epochs):
    if type(max_epochs) is not int or max_epochs<1:
        raise ValueError("positive invocation epoch budget required")
    root,c=_contract(root,sha)
    base=c["source_contract"]; p,e=hp._policy(base["policy"])
    t=base["policy"]["training"]
    rank,world,device=hp._rank_context(e)
    use_fsdp=c["mode"]=="fsdp2"
    lock=root/"RUNNING.lock"; owned=False
    old=torch.are_deterministic_algorithms_enabled()
    try:
        layout=hp._layout(e,rank,world,device)
        def acquire():
            nonlocal owned
            with lock.open("x") as f: f.write(str(os.getpid()))
            owned=True
        hp._rank0(rank,world,acquire)
        def validate():
            if _source(c["spec"])[2]!=c: raise ValueError("frozen source changed")
        hp._all_validate(world,validate)
        paths,rows,parent=_ledger(root,c,sha)
        if len(rows)==p["epochs"]:
            return hp._rank0(rank,world,lambda:_best(root,c,sha,paths,rows,publish=True))
        runtime=[{**v,**layout[i]} for i,v in enumerate(hp._runtime(device,world))]
        def freeze_runtime():
            path=root/"runtime.json"
            if path.exists():
                if _read(path)!=runtime: raise ValueError("rank runtime changed")
            else:
                from .native_pair import archive_pair
                archive_pair(path,runtime)
            return digest(path)
        runtime_sha=hp._rank0(rank,world,freeze_runtime)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(p["seed"])
        net=DissectionNet(p["channels"])
        configure_transfer(net,p["transfer"])
        net.to(device)
        if use_fsdp:
            from torch.distributed.fsdp import fully_shard
            from torch.distributed.device_mesh import init_device_mesh
            fully_shard(net,mesh=init_device_mesh("cuda",(world,)),reshard_after_forward=True)
            model=net
        else:
            model=torch.nn.parallel.DistributedDataParallel(net,device_ids=[device.index] if device.type=="cuda" else None,
                                                             broadcast_buffers=False)
        opt=torch.optim.AdamW(model.parameters(),lr=p["learning_rate"])
        shards=_shard_counts(model)
        if use_fsdp and (not shards["dtensor_parameters"] or shards["local_parameter_elements"]>=shards["global_parameter_elements"]):
            raise ValueError("actual parameter sharding required")
        def step(x,y,ex,spacing):
            opt.zero_grad(set_to_none=True)
            z=model(x)
            loss=partial_loss(z,y,ex,dice_weight=p["dice_weight"],thin_weight=p["thin_weight"])
            g=t["geometry"]
            if g["volume_weight"] or g["interface_weight"]:
                v,a,_=geometry_terms(z,y,ex,[spacing])
                loss=loss+g["volume_weight"]*v+g["interface_weight"]*a
            active=int(bool(y.any() or ex[:,1:].any()))
            n=torch.tensor(active,device=device); dist.all_reduce(n)
            flag=torch.tensor(int(torch.isfinite(loss)),device=device); dist.all_reduce(flag,op=dist.ReduceOp.MIN)
            if not int(flag): raise ValueError("nonfinite loss")
            # All ranks perform forward and backward, including empty
            # supervision. All-inactive batches do not update AdamW.
            (loss*(world/max(1,int(n)))).backward()
            flag=torch.tensor(int(all(v.grad is None or _finite(v.grad) for v in model.parameters())),device=device)
            dist.all_reduce(flag,op=dist.ReduceOp.MIN)
            if not int(flag): raise ValueError("nonfinite gradient")
            if int(n): opt.step()
            flag=torch.tensor(int(all(_finite(v) for v in model.parameters())),device=device)
            dist.all_reduce(flag,op=dist.ReduceOp.MIN)
            if not int(flag): raise ValueError("nonfinite updated state")
            return float(loss.detach()),active,int(bool(n))
        if paths:
            # Materialize AdamW state in a synthetic step; both parameters
            # and optimizer are then overwritten by the checked DCP state.
            size=tuple(p["patch_size"])
            x=torch.zeros((1,1,*size),device=device)
            y=torch.zeros((1,*size),dtype=torch.long,device=device)
            ex=torch.ones((1,7),dtype=torch.bool,device=device)
            step(x,y,ex,[1.,1.,1.])
            m,o=get_state_dict(model,opt); state={"model":m,"optimizer":o}
            dcp.load(state,checkpoint_id=paths[-1]/"dcp")
            missing=set_state_dict(model,opt,model_state_dict=state["model"],optim_state_dict=state["optimizer"])
            if missing.missing_keys or missing.unexpected_keys: raise ValueError("checkpoint model keys differ")
            del m,o,state
            if _signature(model,opt)!=rows[-1]["ranks"][rank]["signature"]:
                raise ValueError("restored model or optimizer signature differs")
        cache_root=Path(base["policy"]["cache"])
        cd=_read(cache_root/"manifest.json")
        items={k:cache.Cached(cache_root,k,v) for k,v in cd["cases"].items()}
        train=[k for k,v in cd["cases"].items() if v["split"]=="train"]
        val=[k for k,v in cd["cases"].items() if v["split"]=="validation"]
        patch={**p,"loss":{"kind":"ce"},"foreground_sampling":"class"}
        for epoch in range(len(rows)+1,min(p["epochs"],len(rows)+max_epochs)+1):
            torch.manual_seed((p["seed"]+epoch+rank*1000003)%2**32)
            model.train(); total=torch.zeros(2,dtype=torch.float64,device=device); updates=0
            if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
            _sync(device); start=time.perf_counter()
            for idx in partition_indices(len(train),world,rank,seed=p["seed"],epoch=epoch):
                key=train[idx]; item=items[key]
                rng=np.random.default_rng(np.random.SeedSequence([p["seed"],epoch,idx]))
                ex=torch.tensor([base["flags"][key]],dtype=torch.bool,device=device)
                for a,b in item.patches(patch,rng,validation=False):
                    x,y=torch.from_numpy(a).to(device),torch.from_numpy(b).to(device)
                    x=hp.v2._augment(x,t["augmentation"])
                    loss,n,u=step(x,y,ex,item.spatial.spacing.tolist())
                    total+=torch.tensor([loss,n],dtype=torch.float64,device=device); updates+=u
            if device.type=="cuda": torch.cuda.synchronize(device)
            elapsed=time.perf_counter()-start
            dist.all_reduce(total)
            if not updates or not int(total[1]): raise ValueError("no informative rank patches")
            # FSDP forwards are collective: every rank traverses the same
            # fixed validation patches. Only rank zero's score is recorded.
            model.eval(); scores=[]
            with torch.no_grad():
                for i,key in enumerate(val):
                    ex=torch.tensor([base["flags"][key]],dtype=torch.bool,device=device)
                    rng=np.random.default_rng(np.random.SeedSequence([p["seed"],0,i]))
                    for a,b in items[key].patches(patch,rng,validation=True):
                        if not b.any() and not ex[:,1:].any(): continue
                        x,y=torch.from_numpy(a).to(device),torch.from_numpy(b).to(device)
                        scores.append(float(partial_loss(model(x),y,ex,dice_weight=0.,thin_weight=0.)))
            if not scores or not np.isfinite(scores).all(): raise ValueError("invalid validation")
            observation={"rank":rank,"elapsed_s":elapsed,"validation_ce":float(np.mean(scores)),**shards,
                         "peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                         "signature":_signature(model,opt)}
            ranks=[None]*world; dist.all_gather_object(ranks,observation)
            if any(not math.isclose(v["validation_ce"],ranks[0]["validation_ce"],rel_tol=1e-6,abs_tol=1e-7) for v in ranks):
                raise ValueError("replicated collective validation differs")
            row={"epoch":epoch,"train_loss":float(total[0]/total[1]),"validation_loss":ranks[0]["validation_ce"],
                 "updates":updates,"informative_rank_patches":int(total[1]),
                 "elapsed_s":max(v["elapsed_s"] for v in ranks),"ranks":ranks}
            # DCP shard checkpoint and CPU full model snapshot for independent
            # best-epoch export. No full optimizer gathering.
            def stage():
                tmp=Path(tempfile.mkdtemp(prefix=".epoch-fsdp-",dir=root))
                return str(tmp)
            tmp=Path(hp._rank0(rank,world,stage))
            m,o=get_state_dict(model,opt)
            dcp.save({"model":m,"optimizer":o},checkpoint_id=tmp/"dcp")
            del m,o
            full=get_model_state_dict(model,options=StateDictOptions(full_state_dict=True,cpu_offload=True))
            dest=root/f"epoch-{epoch:06d}"
            def publish():
                if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
                if _code()!=c["code"]: raise ValueError("implementation changed")
                torch.save(full,tmp/"model.pt")
                r={"schema":SCHEMA+".epoch","contract_sha256":sha,"runtime_sha256":runtime_sha,
                   "parent":parent,"dcp_files":_files(tmp/"dcp"),"model_sha256":digest(tmp/"model.pt"),"row":row}
                dump_json(tmp/"receipt.json",r)
                os.rename(tmp,dest)
                return digest(dest/"receipt.json")
            parent=hp._rank0(rank,world,publish)
            del full
            paths.append(dest); rows.append(row)
        if len(rows)==p["epochs"]:
            return hp._rank0(rank,world,lambda:_best(root,c,sha,paths,rows,publish=True))
        return {"state":"EPOCH_BUDGET_REACHED","epochs_completed":len(rows)}
    finally:
        torch.use_deterministic_algorithms(old)
        if owned: lock.unlink(missing_ok=True)
        if dist.is_initialized(): dist.destroy_process_group()


def compare(a,sha_a,b,sha_b):
    """Matched training measurements; no claimed communication-only timing."""
    ra,ca=_contract(a,sha_a); rb,cb=_contract(b,sha_b)
    if ca["mode"]!="ddp" or cb["mode"]!="fsdp2" or ca["source_contract"]!=cb["source_contract"]:
        raise ValueError("matched DDP/FSDP source contract required")
    if _read(ra/"runtime.json")!=_read(rb/"runtime.json"):
        raise ValueError("runtime/layout differs")
    aa=status(ra,sha_a); bb=status(rb,sha_b)
    if aa["state"]!="DEVELOPMENT_EXPORT_CHECKED" or bb["state"]!="DEVELOPMENT_EXPORT_CHECKED":
        raise ValueError("complete matched runs required")
    rows=[]
    for x,y in zip(aa["history"],bb["history"]):
        if (x["updates"],x["informative_rank_patches"])!=(y["updates"],y["informative_rank_patches"]):
            raise ValueError("unmatched optimization work")
        rows.append({"epoch":x["epoch"],"ddp_seconds":x["elapsed_s"],"fsdp_seconds":y["elapsed_s"],
                     "throughput_ratio":x["elapsed_s"]/y["elapsed_s"],
                     "ddp_peak_bytes":max(v["peak_allocated_bytes"] for v in x["ranks"]),
                     "fsdp_peak_bytes":max(v["peak_allocated_bytes"] for v in y["ranks"]),
                     "validation_ce_delta":y["validation_loss"]-x["validation_loss"]})
    return {"epochs":rows,"scope":"matched measured training epoch comparison; not isolated collective time or clinical accuracy"}


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__); sub=q.add_subparsers(dest="command",required=True)
    a=sub.add_parser("init"); a.add_argument("spec"); a.add_argument("output")
    for k in ("run","status"):
        a=sub.add_parser(k); a.add_argument("root"); a.add_argument("sha256")
        if k=="run": a.add_argument("--max-epochs",type=int,required=True)
    a=sub.add_parser("compare"); a.add_argument("ddp"); a.add_argument("ddp_sha"); a.add_argument("fsdp"); a.add_argument("fsdp_sha")
    args=q.parse_args(argv)
    r=create(args.spec,args.output) if args.command=="init" else run(args.root,args.sha256,max_epochs=args.max_epochs) if args.command=="run" else status(args.root,args.sha256) if args.command=="status" else compare(args.ddp,args.ddp_sha,args.fsdp,args.fsdp_sha)
    if int(os.environ.get("RANK","0"))==0: print(json.dumps(r,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
