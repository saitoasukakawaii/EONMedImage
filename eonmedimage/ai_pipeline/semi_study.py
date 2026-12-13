"""Matched supervised/EMA development ablation with a simulated unlabeled pool.

The withheld subset consists ONLY of predeclared training patients.
Its reference masks are not read for optimization or patch selection.
Validation/test cases do not enter optimization. Fixed epochs, not a
clinical model. All checkpoints and per-case evidence remain local.
"""
import json,os,tempfile
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume
from .contracts import ModelSpec,resolve_device
from .dataset import load_manifest
from .patch_training import _model
from .semisupervised import consistency_step
from .cohort import run_cohort
from .experiments import compare_studies

def _spec(doc):
    required={"model","unlabeled_train_groups","patch_size","epochs","steps_per_epoch","learning_rate",
              "mean","std","seed","threshold","weight","ema","strong_noise_std","min_test_dice","max_host_bytes"}
    if not isinstance(doc,dict) or set(doc)!=required or doc["model"].get("classes")!=3:
        raise ValueError("explicit matched TL/FL ablation policy required")
    g=doc["unlabeled_train_groups"]
    if not isinstance(g,list) or not g or any(not isinstance(x,str) or not x for x in g) or len(set(g))!=len(g):
        raise ValueError("unique withheld training group IDs required")
    p=doc["patch_size"]
    if not isinstance(p,list) or len(p)!=3 or any(type(n)is not int or n<2 for n in p) or np.prod(p)>16_000_000:
        raise ValueError("invalid patch size")
    if any(type(doc[k])is not int or doc[k]<1 for k in ("epochs","steps_per_epoch","max_host_bytes")) or type(doc["seed"])is not int or not 0<=doc["seed"]<2**32:
        raise ValueError("invalid study budgets")
    for k in ("learning_rate","mean","std","threshold","weight","ema","strong_noise_std","min_test_dice"):
        if not np.isfinite(doc[k]): raise ValueError("nonfinite study policy")
    if doc["learning_rate"]<=0 or doc["std"]<=0 or not .5<doc["threshold"]<=1 or doc["weight"]<=0 or not 0<=doc["ema"]<1 or doc["strong_noise_std"]<0 or not 0<=doc["min_test_dice"]<=1:
        raise ValueError("invalid ablation hyperparameters")

def split_development(manifest,groups):
    cases=load_manifest(manifest,verify=False)
    train=[c for c in cases if c.split=="train"]
    withheld=set(groups)
    if not withheld or not withheld<={c.group for c in train}:
        raise ValueError("unlabeled groups must be exclusively training groups")
    labeled=[c for c in train if c.group not in withheld]
    unlabeled=[c for c in train if c.group in withheld]
    validation=[c for c in cases if c.split=="validation"]
    if not labeled or not unlabeled or not validation or not any(c.split=="test" for c in cases):
        raise ValueError("labeled/unlabeled training, validation and test groups required")
    return labeled,unlabeled,validation

def _identity():
    return {p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name("semisupervised.py"),
                                       Path(__file__).with_name("patch_training.py"),Path(__file__).with_name("multiscale.py"),Path(__file__).with_name("unet.py")]}

def _patch(image,ref,size,rng,*,foreground):
    shape=np.asarray(image.shape); size=np.asarray(size)
    if np.any(shape<size): raise ValueError("source smaller than fixed patch")
    if ref is not None and foreground and rng.random()<.75:
        idx=np.flatnonzero(ref.data)
        if not len(idx): raise ValueError("empty labeled training image")
        c=np.array(np.unravel_index(int(rng.choice(idx)),image.shape))
        lo=np.clip(c-size//2,0,shape-size)
    else:
        lo=np.array([rng.integers(0,n-m+1) for n,m in zip(shape,size)])
    sl=tuple(slice(int(a),int(a+b)) for a,b in zip(lo,size))
    return image.data[sl],ref.data[sl] if ref is not None else None

def _unlabeled_image(case):
    if digest(case.image)!=case.image_sha256: raise ValueError("unlabeled image changed")
    return read_volume(case.image)

def train_ablation(manifest,specification,directory,*,device="cpu",reuse=False):
    """Run both variants; verified completed variants reused, partial variants retried explicitly."""
    import torch,copy
    spec=json.loads(Path(specification).read_text()); _spec(spec)
    device=resolve_device(device)
    labeled,unlabeled,validation=split_development(manifest,spec["unlabeled_train_groups"])
    # Detect content duplicates across all development images without loading
    # withheld labels or test data. Complete split verification precedes scoring.
    from .contracts import numeric_image_fingerprint
    seen=set()
    for c in [*labeled,*unlabeled,*validation]:
        if digest(c.image)!=c.image_sha256: raise ValueError("development image changed")
        image=read_volume(c.image); key=numeric_image_fingerprint(image)
        if key in seen: raise ValueError("duplicate development image content")
        seen.add(key)
    root=Path(directory).absolute()
    contract={"schema":"eonmedimage.ai.semi-study.v1","source_manifest_sha256":digest(manifest),
              "policy":spec,"device":device,"torch":str(torch.__version__),"numpy":np.__version__,
              "cuda_build":torch.version.cuda,"implementation":_identity(),
              "device_name":torch.cuda.get_device_name(device) if device.startswith("cuda:") else "CPU",
              "labeled_groups":sorted({c.group for c in labeled}),"unlabeled_groups":sorted({c.group for c in unlabeled})}
    if root.is_symlink(): raise ValueError("unsafe ablation directory")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("changed ablation contract")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    lock=root/"TRAIN.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        reports={}
        for name,weight in (("supervised",0.),("ema",spec["weight"])):
            folder=root/name
            if folder.exists():
                if not reuse or folder.is_symlink(): raise FileExistsError(folder)
                r=json.loads((folder/"receipt.json").read_text())
                if r["contract_sha256"]!=digest(root/"contract.json") or r["variant"]!=name or r["asset_sha256"]!=digest(folder/"model.pt"):
                    raise ValueError("trained ablation variant identity differs")
                reports[name]=r; continue
            torch.manual_seed(spec["seed"])
            student=_model(spec["model"]).to(device); teacher=copy.deepcopy(student)
            optimizer=torch.optim.AdamW(student.parameters(),lr=spec["learning_rate"])
            history=[]
            def tensor(a):
                return torch.from_numpy(np.ascontiguousarray(((a.astype(np.float32)-spec["mean"])/spec["std"])[None,None])).to(device)
            for epoch in range(spec["epochs"]):
                rng=np.random.default_rng(np.random.SeedSequence([spec["seed"],epoch]))
                values=[]
                for step in range(spec["steps_per_epoch"]):
                    lc=labeled[int(rng.integers(len(labeled)))]; uc=unlabeled[int(rng.integers(len(unlabeled)))]
                    image,ref=lc.load()
                    if not set(map(int,np.unique(ref.data)))<={0,1,2}: raise ValueError("unknown training labels")
                    x,y=_patch(image,ref,spec["patch_size"],rng,foreground=True)
                    u=_unlabeled_image(uc); weak,_=_patch(u,None,spec["patch_size"],rng,foreground=False)
                    strong=weak.astype(np.float32)+rng.normal(0,spec["strong_noise_std"],size=weak.shape).astype(np.float32)
                    # Identical labeled inputs, initialization and optimizer schedule.
                    # The zero-weight control sees the same forward computations
                    # (architectures have no batch-running statistics).
                    row=consistency_step(student,teacher,optimizer,tensor(x),
                        torch.from_numpy(np.ascontiguousarray(y.astype(np.int64)[None])).to(device),
                        tensor(weak),tensor(strong),threshold=spec["threshold"],weight=weight,ema=spec["ema"],classes=3)
                    values.append(row)
                # Fixed, validation-only patch monitoring, no early stopping.
                student.eval(); vrng=np.random.default_rng(spec["seed"]); val=[]
                with torch.inference_mode():
                    for c in validation:
                        image,ref=c.load(); x,y=_patch(image,ref,spec["patch_size"],vrng,foreground=False)
                        logits=student(tensor(x))
                        val.append(float(torch.nn.functional.cross_entropy(logits.float(),torch.from_numpy(np.ascontiguousarray(y.astype(np.int64)[None])).to(device)).cpu()))
                row={"epoch":epoch+1,"supervised_loss":float(np.mean([v["supervised_loss"] for v in values])),
                     "consistency_loss":float(np.mean([v["consistency_loss"] for v in values])),
                     "accepted_fraction":float(np.mean([v["accepted_fraction"] for v in values])),
                     "validation_ce":float(np.mean(val))}
                if not np.isfinite(list(row.values())).all(): raise ValueError("nonfinite epoch receipt")
                history.append(row)
            with tempfile.TemporaryDirectory(prefix=".semi-",dir=root) as d:
                stage=Path(d)/"variant"; stage.mkdir()
                student=student.cpu().eval()
                with torch.inference_mode(): model=torch.jit.trace(student,torch.zeros(1,1,*spec["patch_size"]))
                with (stage/"model.pt").open("xb") as stream: torch.jit.save(model,stream)
                r={"variant":name,"state":"TRAINED_NOT_HELD_OUT_QUALIFIED","contract_sha256":digest(root/"contract.json"),
                   "asset_sha256":digest(stage/"model.pt"),"history":history,
                   "scope":"fixed-budget simulated unlabeled training; no withheld reference read in optimization"}
                dump_json(stage/"receipt.json",r)
                if folder.exists() or folder.is_symlink(): raise FileExistsError(folder)
                os.rename(stage,folder)
            reports[name]=r
        result={"state":"TRAINED_NOT_HELD_OUT_QUALIFIED","contract_sha256":digest(root/"contract.json"),"models":reports}
        dump_json(root/"training-receipt.json",result); return result
    finally:
        torch.use_deterministic_algorithms(old); lock.unlink(missing_ok=True)

def evaluate_ablation(manifest,directory,*,reuse=False):
    root=Path(directory).absolute()
    if root.is_symlink() or (root/"TRAIN.lock").exists() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("unsafe or active ablation")
    c=json.loads((root/"contract.json").read_text()); spec=c["policy"]; _spec(spec)
    if c["source_manifest_sha256"]!=digest(manifest) or c["implementation"]!=_identity():
        raise ValueError("source or implementation differs")
    # Full duplicate checks here, before test inference.
    test=[case for case in load_manifest(manifest) if case.split=="test"]
    if not test: raise ValueError("missing held-out cases")
    trained=json.loads((root/"training-receipt.json").read_text())
    docs={}
    for name in ("supervised","ema"):
        r=json.loads((root/name/"receipt.json").read_text())
        if trained["models"][name]!=r or r["variant"]!=name or r["contract_sha256"]!=digest(root/"contract.json") or r["state"]!="TRAINED_NOT_HELD_OUT_QUALIFIED" or r["asset_sha256"]!=digest(root/name/"model.pt"):
            raise ValueError("both frozen ablation models required")
        m=ModelSpec("monai",name,"semi-v1",r["asset_sha256"],"CT_BODY",(1,2),(1,2))
        docs[name]={"model":m.to_dict(),"config":{"model_path":str(root/name/"model.pt"),
          "roi_size":spec["patch_size"],"mean":spec["mean"],"std":spec["std"],"streaming_classes":3,"max_host_bytes":spec["max_host_bytes"]}}
    lock=root/"EVAL.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        reports={}
        for name,doc in docs.items():
            cfg=root/f"{name}-inference.json"
            if cfg.exists():
                if not reuse or json.loads(cfg.read_text())!=doc: raise ValueError("inference configuration changed")
            else: dump_json(cfg,doc)
            reports[name]=run_cohort(manifest,cfg,root/f"{name}-test",device=c["device"],min_dice=spec["min_test_dice"],
                                      min_cases=len(test),min_reference_cases=len(test),reuse=reuse)
        paired=compare_studies(manifest,root/"supervised-test",{"ema":root/"ema-test"},seed=spec["seed"])
        result={"passed":all(r["passed"] for r in reports.values()) and paired["passed"],"models":reports,
                "paired":paired,"contract_sha256":digest(root/"contract.json"),
                "scope":"matched simulated unlabeled ablation; no prospective external clinical claim"}
        dump_json(root/"test-result.json",result); return result
    finally: lock.unlink(missing_ok=True)
