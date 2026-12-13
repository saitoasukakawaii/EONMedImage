"""Versioned epoch-resumable partial-label development training.

Keeps the v1 trainer untouched. No test cases, automatic job submission,
implicit lock stealing, or clinical qualification.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import torch

from ..exchange.bundle import digest, dump_json
from .contracts import resolve_device
from .geometry_loss import geometry_terms
from .partial_training import DissectionNet, PointwiseLoRA, configure_transfer, partial_loss, LABELS
from .partial_data import development as _development, load_case
from .partial_pseudo import pseudo_loss
from .patch_training import _patches

SCHEMA = "eonmedimage.ai.partial-resume.v2"
CODE = ("partial_resume.py", "partial_training.py", "partial_pseudo.py",
        "geometry_loss.py", "multiscale.py", "patch_training.py", "patch_sampling.py",
        "dataset.py", "contracts.py", "dissection_research.py", "partial_data.py")
BASE = {"channels", "transfer", "patch_size", "patches_per_case", "epochs", "learning_rate",
        "mean", "std", "seed", "foreground_fraction", "max_case_voxels", "dice_weight",
        "thin_weight", "min_positive_train_groups"}


def _read(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _code():
    return {k: digest(Path(__file__).parent/k) for k in CODE}


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _policy(doc):
    if not isinstance(doc, dict) or set(doc) != {"base", "geometry", "ema", "augmentation"}:
        raise ValueError("explicit versioned training policy required")
    p = doc["base"]
    if (not isinstance(p, dict) or set(p) != BASE
            or type(p["channels"]) is not int or not 4 <= p["channels"] <= 32
            or any(type(p[k]) is not int or p[k] < 1 for k in ("epochs", "patches_per_case", "max_case_voxels"))
            or max(p["epochs"], p["patches_per_case"]) > 10000
            or type(p["seed"]) is not int or not 0 <= p["seed"] < 2**32
            or not isinstance(p["patch_size"], list) or len(p["patch_size"]) != 3
            or any(type(v) is not int or v < 2 for v in p["patch_size"])
            or math.prod(p["patch_size"]) > 2000000
            or any(not _number(p[k]) for k in ("learning_rate", "mean", "std", "foreground_fraction",
                                             "dice_weight", "thin_weight"))
            or min(p["learning_rate"], p["std"]) <= 0 or not 0 <= p["foreground_fraction"] <= 1
            or min(p["dice_weight"], p["thin_weight"]) < 0
            or not isinstance(p["min_positive_train_groups"], dict)
            or set(p["min_positive_train_groups"]) != set(LABELS)
            or any(type(v) is not int or v < 0 for v in p["min_positive_train_groups"].values())):
        raise ValueError("invalid explicit base policy")
    t = p["transfer"]
    if not isinstance(t, dict) or t.get("mode") not in ("scratch", "full", "frozen", "lora"):
        raise ValueError("explicit transfer mode required")
    fields = {"mode"} if t["mode"] == "scratch" else {"mode", "encoder_path", "encoder_sha256"}
    if t["mode"] == "lora":
        fields |= {"rank", "alpha"}
    if set(t) != fields:
        raise ValueError("invalid transfer fields")
    if t["mode"] != "scratch":
        asset = Path(t["encoder_path"])
        if asset.is_symlink() or not asset.is_file() or digest(asset) != t["encoder_sha256"]:
            raise ValueError("encoder identity differs")
    if t["mode"] == "lora" and (type(t["rank"]) is not int or not 1 <= t["rank"] <= p["channels"]
                               or not _number(t["alpha"]) or t["alpha"] <= 0):
        raise ValueError("invalid LoRA policy")
    for key, fields in (("geometry", {"volume_weight", "interface_weight"}),
                        ("augmentation", {"noise_std", "scale_jitter", "shift_std"})):
        obj = doc[key]
        if not isinstance(obj, dict) or set(obj) != fields or any(not _number(v) or v < 0 for v in obj.values()):
            raise ValueError("invalid "+key+" policy")
    if doc["augmentation"]["scale_jitter"] >= 1:
        raise ValueError("scale jitter must be below one")
    e = doc["ema"]
    if e is not None:
        if (not isinstance(e, dict) or set(e) != {"decay", "warmup_epochs", "classes", "thresholds",
                                                "min_margin", "consistency_weight", "min_positive_groups"}
                or not _number(e["decay"]) or not 0 <= e["decay"] < 1
                or type(e["warmup_epochs"]) is not int or not 0 <= e["warmup_epochs"] < p["epochs"]
                or not isinstance(e["classes"], list) or not e["classes"]
                or any(type(k) is not int or not 1 <= k <= 6 for k in e["classes"])
                or len(set(e["classes"])) != len(e["classes"])
                or not isinstance(e["thresholds"], list) or len(e["thresholds"]) != 6
                or any(not _number(v) or not .5 < v <= 1 for v in e["thresholds"])
                or not _number(e["min_margin"]) or not 0 <= e["min_margin"] <= 1
                or not _number(e["consistency_weight"]) or e["consistency_weight"] <= 0
                or type(e["min_positive_groups"]) is not int or e["min_positive_groups"] < 1):
            raise ValueError("invalid explicit EMA policy")
    return p


def _runtime(device):
    return {"device": device, "torch": str(torch.__version__), "numpy": np.__version__,
            "python_sha256": digest(sys.executable), "threads": torch.get_num_threads(),
            "cuda_build": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda:") else "CPU",
            "cuda_capability": list(torch.cuda.get_device_capability(device)) if device.startswith("cuda:") else None,
            "deterministic_algorithms": True}


def _inputs(manifest, declaration, policy_path, device):
    paths = {k: str(Path(v).absolute()) for k,v in (("dataset", manifest), ("declaration", declaration),
                                                  ("policy", policy_path))}
    hashes = {k: digest(v) for k,v in paths.items()}
    doc = _read(paths["policy"])
    p = _policy(doc)
    cases, flags, coverage = _development(paths["dataset"], paths["declaration"], p["max_case_voxels"])
    if any(coverage["train"][k] < n for k,n in p["min_positive_train_groups"].items()):
        raise ValueError("insufficient positive training groups")
    e = doc["ema"]
    if e and any(coverage["train"][name] < e["min_positive_groups"]
                 for name,idx in LABELS.items() if idx in e["classes"]):
        raise ValueError("EMA class lacks explicit positive training examples")
    if any(digest(paths[k]) != v for k,v in hashes.items()):
        raise ValueError("training inputs changed")
    contract = {"schema": SCHEMA, "paths": paths, "input_sha256": hashes, "policy": doc,
                "flags": flags, "positive_group_coverage": coverage, "code_sha256": _code(),
                "runtime": _runtime(device)}
    return contract, cases


def create_run(manifest, declaration, policy_path, destination, *, device):
    device = resolve_device(device)
    contract, _ = _inputs(manifest, declaration, policy_path, device)
    root = Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".partial-v2-", dir=root.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        dump_json(stage/"contract.json", contract)
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        os.rename(stage, root)
    return {"state": "FROZEN_NOT_TRAINED", "contract_sha256": digest(root/"contract.json")}


def _contract(root, sha):
    root = Path(root).absolute()
    if root.is_symlink() or not root.is_dir() or digest(root/"contract.json") != sha:
        raise ValueError("frozen training contract identity differs")
    c = _read(root/"contract.json")
    if c.get("schema") != SCHEMA or c["code_sha256"] != _code():
        raise ValueError("training implementation differs; use pinned source")
    return root,c


def _ledger(root,c,sha):
    paths = sorted(p for p in root.iterdir() if p.name.startswith("epoch-"))
    if len(paths) > c["policy"]["base"]["epochs"]:
        raise ValueError("epoch chain exceeds frozen budget")
    rows = []
    parent = None
    for i,p in enumerate(paths,1):
        if (p.name != f"epoch-{i:06d}" or p.is_symlink() or not p.is_dir()
                or set(x.name for x in p.iterdir()) != {"checkpoint.pt","receipt.json"}
                or any(x.is_symlink() for x in p.iterdir())):
            raise ValueError("incomplete or discontinuous epoch directory")
        r = _read(p/"receipt.json")
        if (set(r) != {"schema","contract_sha256","parent_receipt_sha256","checkpoint_sha256","row"}
                or r["schema"] != SCHEMA+".epoch" or r["contract_sha256"] != sha
                or r["parent_receipt_sha256"] != parent or r["checkpoint_sha256"] != digest(p/"checkpoint.pt")
                or r["row"]["epoch"] != i):
            raise ValueError("epoch receipt or checkpoint identity differs")
        row = r["row"]
        fields = {"epoch","train_loss","validation_loss","optimizer_updates","validation_patches",
                  "pseudo_accepted","volume_proxy_mean","interface_proxy_mean"}
        if (set(row) != fields or any(not _number(row[k]) for k in ("train_loss","validation_loss",
                        "volume_proxy_mean","interface_proxy_mean"))
                or any(type(row[k]) is not int or row[k] < 1 for k in ("optimizer_updates","validation_patches"))
                or not isinstance(row["pseudo_accepted"],dict) or set(row["pseudo_accepted"]) != set(map(str,range(1,7)))
                or any(type(v) is not int or v < 0 for v in row["pseudo_accepted"].values())):
            raise ValueError("invalid epoch metrics")
        rows.append(row)
        parent = digest(p/"receipt.json")
    return paths, rows, parent


def _checkpoint(path,sha,row,ema):
    s = torch.load(path/"checkpoint.pt",map_location="cpu",weights_only=True)
    if (not isinstance(s,dict) or set(s) != {"schema","contract_sha256","row","student","teacher","optimizer"}
            or s["schema"] != SCHEMA+".checkpoint" or s["contract_sha256"] != sha or s["row"] != row
            or (s["teacher"] is None) != (ema is None)):
        raise ValueError("checkpoint contents differ from epoch receipt")
    return s


def _cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def _publish_epoch(root,sha,row,student,teacher,opt,parent):
    dest = root/f"epoch-{row['epoch']:06d}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(prefix=".epoch-v2-",dir=root) as tmp:
        stage = Path(tmp)/"epoch"
        stage.mkdir()
        with (stage/"checkpoint.pt").open("xb") as stream:
            torch.save({"schema":SCHEMA+".checkpoint","contract_sha256":sha,"row":row,
                        "student":_cpu_state(student),"teacher":None if teacher is None else _cpu_state(teacher),
                        "optimizer":opt.state_dict()},stream)
            stream.flush()
            os.fsync(stream.fileno())
        dump_json(stage/"receipt.json",{"schema":SCHEMA+".epoch","contract_sha256":sha,
                  "parent_receipt_sha256":parent,"checkpoint_sha256":digest(stage/"checkpoint.pt"),"row":row})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        os.rename(stage,dest)
    return dest,digest(dest/"receipt.json")


def _export_model(c,sha,path,row):
    # Reconstruct the actual best checkpoint on CPU; LoRA is merged on CPU
    # both when exporting and independently verifying. No pretrained file
    # is required to reconstruct a complete saved state.
    p = c["policy"]["base"]
    with torch.random.fork_rng(devices=[]):
        model = DissectionNet(p["channels"])
        t = p["transfer"]
        if t["mode"] == "lora":
            model.encoder["fuse"][0] = PointwiseLoRA(model.encoder["fuse"][0],t["rank"],t["alpha"])
        model.load_state_dict(_checkpoint(path,sha,row,c["policy"]["ema"])["student"],strict=True)
        if t["mode"] == "lora":
            model.encoder["fuse"][0] = model.encoder["fuse"][0].merged()
    if any(not torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point()):
        raise ValueError("nonfinite export weights")
    return model.cpu().eval()


def _final_record(c,sha,paths,rows,assets):
    best = min(range(len(rows)),key=lambda i:rows[i]["validation_loss"])
    return {"schema":"eonmedimage.ai.partial-training.v2",
            "state":"TRAINED_DEVELOPMENT_NOT_HELD_OUT_QUALIFIED",
            "contract_sha256":sha,"input_sha256":c["input_sha256"],"policy":c["policy"]["base"],
            "objective_policy":c["policy"],"code_sha256":c["code_sha256"],"device":c["runtime"]["device"],
            "positive_group_coverage":c["positive_group_coverage"],"history":rows,
            "best_epoch":best+1,"best_validation_loss":rows[best]["validation_loss"],
            "best_epoch_receipt_sha256":digest(paths[best]/"receipt.json"),
            "last_epoch_receipt_sha256":digest(paths[-1]/"receipt.json"),"assets":assets,
            "scope":"common marginal CE validation selection; development only, no clinical accuracy"}


def _final(root,c,sha,paths,rows):
    if len(rows) != c["policy"]["base"]["epochs"]:
        raise ValueError("training epoch budget not complete")
    dest = root/"final"
    best = min(range(len(rows)),key=lambda i:rows[i]["validation_loss"])
    model = _export_model(c,sha,paths[best],rows[best])
    if dest.exists() or dest.is_symlink():
        if (dest.is_symlink() or not dest.is_dir() or
                set(x.name for x in dest.iterdir()) != {"model.pt","encoder.pt","receipt.json"}
                or any(x.is_symlink() for x in dest.iterdir())):
            raise ValueError("invalid final export directory")
        assets = {k:digest(dest/k) for k in ("model.pt","encoder.pt")}
        record = _final_record(c,sha,paths,rows,assets)
        if _read(dest/"receipt.json") != record:
            raise ValueError("final export receipt differs")
        for k,state in (("model.pt",model.state_dict()),("encoder.pt",model.encoder.state_dict())):
            actual = torch.load(dest/k,map_location="cpu",weights_only=True)
            if set(actual) != set(state) or any(not torch.equal(actual[n],v) for n,v in state.items()):
                raise ValueError("final export tensors differ from best epoch")
        return record
    with tempfile.TemporaryDirectory(prefix=".final-v2-",dir=root) as tmp:
        stage = Path(tmp)/"final"
        stage.mkdir()
        torch.save(model.state_dict(),stage/"model.pt")
        torch.save(model.encoder.state_dict(),stage/"encoder.pt")
        record = _final_record(c,sha,paths,rows,{k:digest(stage/k) for k in ("model.pt","encoder.pt")})
        dump_json(stage/"receipt.json",record)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        os.rename(stage,dest)
    return record


def verify_final(root,sha):
    root,c = _contract(root,sha)
    if (root/"RUNNING.lock").exists() or (root/"RUNNING.lock").is_symlink():
        raise ValueError("training workspace locked")
    if not (root/"final").is_dir() or (root/"final").is_symlink():
        raise ValueError("missing existing final export")
    paths,rows,_ = _ledger(root,c,sha)
    return _final(root,c,sha,paths,rows)


def status(root,sha):
    root,c = _contract(root,sha)
    paths,rows,parent = _ledger(root,c,sha)
    locked = (root/"RUNNING.lock").exists() or (root/"RUNNING.lock").is_symlink()
    done = (root/"final").exists() or (root/"final").is_symlink()
    if locked:
        state = "LOCKED_INSPECT_LOCAL_PROCESS"
    elif done:
        verify_final(root,sha)
        state = "DEVELOPMENT_EXPORT_CHECKED"
    elif len(paths) == c["policy"]["base"]["epochs"]:
        state = "EPOCHS_COMPLETE_EXPORT_PENDING"
    else:
        state = "FROZEN_OR_PARTIAL"
    return {"state":state,"contract_sha256":sha,"epochs_completed":len(paths),
            "epochs_requested":c["policy"]["base"]["epochs"],"last_receipt_sha256":parent,
            "history":rows,"scope":"local artifact checks only; no training or scientific claim"}


def _augment(x,policy):
    scale = 1.+(2*torch.rand((),device=x.device)-1.)*policy["scale_jitter"]
    shift = torch.randn((),device=x.device)*policy["shift_std"]
    return x*scale+shift+torch.randn_like(x)*policy["noise_std"]


def _teacher_logits(teacher,x,eligible):
    with torch.no_grad():
        logits = teacher(x)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite teacher logits")
        allowed = torch.zeros(logits.shape[1],dtype=torch.bool,device=x.device)
        allowed[eligible] = True
        # An unsupported winner abstains, rather than promoting a runner-up.
        keep = allowed[logits.argmax(1)]
        return torch.where(keep[:,None],logits,torch.zeros_like(logits))


def run_epochs(root,sha,*,max_epochs):
    if type(max_epochs) is not int or max_epochs < 1:
        raise ValueError("explicit positive per-invocation epoch budget required")
    root,c = _contract(root,sha)
    lock = root/"RUNNING.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    old = torch.are_deterministic_algorithms_enabled()
    try:
        paths,rows,parent = _ledger(root,c,sha)
        p,doc = c["policy"]["base"],c["policy"]
        if (root/"final").exists() or (root/"final").is_symlink() or len(paths) == p["epochs"]:
            # All epochs already complete; export/check only, no GPU.
            r = _final(root,c,sha,paths,rows)
            return {"state":"DEVELOPMENT_EXPORT_CHECKED","contract_sha256":sha,
                    "epochs_completed":len(paths),"receipt":r}
        device = resolve_device(c["runtime"]["device"])
        fresh,cases = _inputs(c["paths"]["dataset"],c["paths"]["declaration"],c["paths"]["policy"],device)
        if fresh != c:
            raise ValueError("training data, policy, runtime or implementation changed")
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(p["seed"])
        student = DissectionNet(p["channels"])
        configure_transfer(student,p["transfer"])
        student.to(device)
        ema = doc["ema"]
        teacher = copy.deepcopy(student).requires_grad_(False).eval() if ema else None
        opt = torch.optim.AdamW([v for v in student.parameters() if v.requires_grad],lr=p["learning_rate"])
        if paths:
            s = _checkpoint(paths[-1],sha,rows[-1],ema)
            student.load_state_dict(s["student"],strict=True)
            opt.load_state_dict(s["optimizer"])
            if teacher is not None:
                teacher.load_state_dict(s["teacher"],strict=True)
        patch_policy = {**p,"loss":{"kind":"ce"},"foreground_sampling":"class"}
        end = min(p["epochs"],len(paths)+max_epochs)
        for epoch in range(len(paths)+1,end+1):
            seed = (p["seed"]+epoch) % 2**32
            torch.manual_seed(seed)
            if device.startswith("cuda:"):
                torch.cuda.manual_seed_all(seed)
            totals = {str(k):0 for k in range(1,7)}
            tr,va,vols,areas = [],[],[],[]
            for split in ("train","validation"):
                training = split=="train"
                student.train(training)
                rng = np.random.default_rng(np.random.SeedSequence([p["seed"],epoch if training else 0,int(training)]))
                for case in (k for k in cases if k.split == split):
                    image,ref = load_case(case)
                    ex = torch.tensor([c["flags"][case.id]],dtype=torch.bool,device=device)
                    local_policy = patch_policy if ref.data.any() else {**patch_policy,"foreground_fraction":0.}
                    for a,b in _patches(image,ref,local_policy,rng,validation=not training):
                        if not b.any() and not ex[:,1:].any():
                            continue
                        x,y = torch.from_numpy(a).to(device),torch.from_numpy(b).to(device)
                        if training:
                            opt.zero_grad(set_to_none=True)
                        with torch.set_grad_enabled(training):
                            z = student(_augment(x,doc["augmentation"]) if training else x)
                            if training:
                                if ema and epoch > ema["warmup_epochs"]:
                                    q = _teacher_logits(teacher,x,ema["classes"])
                                    loss,detail = pseudo_loss(z,q,y,ex,thresholds=ema["thresholds"],
                                        min_margin=ema["min_margin"],consistency_weight=ema["consistency_weight"],
                                        dice_weight=p["dice_weight"],thin_weight=p["thin_weight"])
                                    for k,n in detail["accepted_by_class"].items():
                                        totals[k]+=n
                                else:
                                    loss = partial_loss(z,y,ex,dice_weight=p["dice_weight"],thin_weight=p["thin_weight"])
                                g = doc["geometry"]
                                if g["volume_weight"] or g["interface_weight"]:
                                    v,a,_ = geometry_terms(z,y,ex,[image.spatial.spacing.tolist()])
                                    loss = loss+g["volume_weight"]*v+g["interface_weight"]*a
                                    vols.append(float(v.detach())); areas.append(float(a.detach()))
                            else:
                                # Identical selection metric across loss, EMA and transfer arms.
                                loss = partial_loss(z,y,ex,dice_weight=0.,thin_weight=0.)
                            if not torch.isfinite(loss):
                                raise ValueError("nonfinite training/validation loss")
                            if training:
                                loss.backward()
                                if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in student.parameters()):
                                    raise ValueError("nonfinite student gradient")
                                opt.step()
                                if any(not torch.isfinite(v).all() for v in student.parameters()):
                                    raise ValueError("nonfinite updated weight")
                                if teacher is not None:
                                    with torch.no_grad():
                                        for a,b in zip(teacher.parameters(),student.parameters()):
                                            a.mul_(ema["decay"]).add_(b,alpha=1-ema["decay"])
                                        for a,b in zip(teacher.buffers(),student.buffers()):
                                            a.copy_(b)
                        (tr if training else va).append(float(loss.detach()))
            if not tr or not va:
                raise ValueError("no informative development patches")
            row = {"epoch":epoch,"train_loss":float(np.mean(tr)),"validation_loss":float(np.mean(va)),
                   "optimizer_updates":len(tr),"validation_patches":len(va),"pseudo_accepted":totals,
                   "volume_proxy_mean":float(np.mean(vols)) if vols else 0.,
                   "interface_proxy_mean":float(np.mean(areas)) if areas else 0.}
            if any(digest(c["paths"][k]) != h for k,h in c["input_sha256"].items()) or _code() != c["code_sha256"]:
                raise ValueError("frozen inputs or code changed during epoch")
            path,parent = _publish_epoch(root,sha,row,student,teacher,opt,parent)
            paths.append(path); rows.append(row)
        if len(paths)==p["epochs"]:
            r = _final(root,c,sha,paths,rows)
            return {"state":"DEVELOPMENT_EXPORT_CHECKED","contract_sha256":sha,
                    "epochs_completed":len(paths),"receipt":r}
        return {"state":"EPOCH_BUDGET_REACHED","contract_sha256":sha,"epochs_completed":len(paths),
                "last_receipt_sha256":parent}
    finally:
        torch.use_deterministic_algorithms(old)
        lock.unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    a = sub.add_parser("init")
    a.add_argument("manifest"); a.add_argument("declaration"); a.add_argument("policy"); a.add_argument("output")
    a.add_argument("--device",required=True)
    for k in ("run","status"):
        a = sub.add_parser(k); a.add_argument("root"); a.add_argument("sha256")
        if k=="run":
            a.add_argument("--max-epochs",type=int,required=True)
    a = p.parse_args(argv)
    result = (create_run(a.manifest,a.declaration,a.policy,a.output,device=a.device) if a.command=="init" else
              run_epochs(a.root,a.sha256,max_epochs=a.max_epochs) if a.command=="run" else status(a.root,a.sha256))
    print(json.dumps(result,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
