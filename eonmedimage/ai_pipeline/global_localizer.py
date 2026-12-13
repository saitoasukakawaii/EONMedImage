"""Whole-field box regression for aortic ROI localization.

This predicts a spatial crop, not a lumen segmentation. Train on development
labels; choose margins using validation only. Final ROI coverage is measured
on the complete source grid. No anatomical or clinical claim.
"""
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume
from ..core.image import ImageVolume,Spatial
from .contracts import fingerprint,numeric_image_fingerprint,resolve_device
from .dataset import load_manifest
from .localization import coverage

def _spec(policy):
    fields={"grid","channels","epochs","learning_rate","seed","hu_window",
            "margins_mm","min_coverage","max_roi_fraction","undercoverage_weight"}
    if not isinstance(policy,dict) or set(policy)!=fields:
        raise ValueError("explicit whole-field localizer policy required")
    n=policy["grid"]
    if not isinstance(n,list) or len(n)!=3 or any(type(x)is not int or x<8 for x in n) or np.prod(n)>1_000_000:
        raise ValueError("invalid bounded coarse grid")
    for k in ("channels","epochs","seed"):
        if type(policy[k])is not int: raise ValueError("integer training policy required")
    if not 4<=policy["channels"]<=32 or not 1<=policy["epochs"]<=10000 or not 0<=policy["seed"]<2**32:
        raise ValueError("invalid training budget")
    h=policy["hu_window"]; m=policy["margins_mm"]
    if not isinstance(h,list) or len(h)!=2 or not np.isfinite(h).all() or h[0]>=h[1]:
        raise ValueError("explicit CT intensity window required")
    if not isinstance(m,list) or not 1<=len(m)<=32 or not np.isfinite(m).all() or min(m)<0 or len(set(m))!=len(m):
        raise ValueError("prespecified distinct nonnegative margins required")
    if not np.isfinite([policy[k] for k in ("learning_rate","min_coverage","max_roi_fraction","undercoverage_weight")]).all() or policy["learning_rate"]<=0 or not 0<policy["min_coverage"]<=1 or not 0<policy["max_roi_fraction"]<=1 or policy["undercoverage_weight"]<0:
        raise ValueError("invalid loss or qualification gates")

def _orientation(image):
    # Canonicalize pure permutations/reflections using the physical LPS
    # direction matrix. No arbitrary anatomical mirroring is permitted.
    d=image.spatial.direction
    order=np.argmax(abs(d),axis=1)
    signs=d[np.arange(3),order]
    expected=np.zeros((3,3))
    expected[np.arange(3),order]=np.sign(signs)
    if len(set(order))!=3 or not np.allclose(d,expected,rtol=0,atol=1e-5):
        raise ValueError("oblique input requires explicit orientation preprocessing")
    return order,np.sign(signs).astype(int)

def canonical_box(image,box,*,inverse=False):
    order,signs=_orientation(image)
    b=np.asarray(box,float)
    if b.shape!=(6,) or not np.isfinite(b).all() or np.any(b<0) or np.any(b>1) or np.any(b[3:]<=b[:3]):
        raise ValueError("invalid box")
    a=b[:3]; z=b[3:]; lo=np.empty(3); hi=np.empty(3)
    for i,j in enumerate(order):
        src,dst=(i,j) if inverse else (j,i)
        lo[dst],hi[dst]=(a[src],z[src]) if signs[i]>0 else (1-z[src],1-a[src])
    return np.r_[lo,hi]

def full_field(image,grid,window):
    """Fixed-shape whole scan. Preserve acquisition direction and endpoint positions.

    Input is expected to be CT Hounsfield units. No labels, adaptive intensity
    statistics, reference-derived crop, or arbitrary reflection are used.
    """
    if image.kind!="intensity" or min(image.shape)<2:
        raise ValueError("scalar whole-field CT required")
    if len(grid)!=3 or any(type(x)is not int or x<2 for x in grid) or np.prod(grid)>1_000_000:
        raise ValueError("bounded whole-field grid required")
    if len(window)!=2 or not np.isfinite(window).all() or window[0]>=window[1]:
        raise ValueError("invalid CT window")
    order,signs=_orientation(image)
    data=np.transpose(image.data,axes=order)
    data=data[tuple(slice(None,None,int(s)) for s in signs)]
    ratio=(np.asarray(data.shape)-1)/(np.asarray(grid)-1)
    # Smooth before reduction; output remains bounded even for full CTA.
    a=ndi.gaussian_filter(data,sigma=np.maximum(0.,ratio/2-.5),output=np.float32)
    out=ndi.affine_transform(a,np.diag(ratio),output_shape=tuple(grid),order=1,prefilter=False,mode="nearest")
    x=(np.clip(out,window[0],window[1])-window[0])/(window[1]-window[0])*2-1
    return np.ascontiguousarray(x,dtype=np.float32)

def reference_box(reference):
    """Half-open normalized bounds; only called on labeled development/scoring data."""
    if reference.kind!="label" or not {1,2}<=set(map(int,np.unique(reference.data))) or not set(map(int,np.unique(reference.data)))<={0,1,2}:
        raise ValueError("explicit nonempty TL/FL reference required")
    mask=reference.data>0; axes=[np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j!=i))) for i in range(3)]
    n=np.asarray(reference.shape,float)
    return np.r_[[a[0] for a in axes]/n,[a[-1]+1 for a in axes]/n].astype(np.float32)

def physical_bounds(image,box,*,margin_mm,max_roi_fraction):
    b=np.asarray(box,float)
    if b.shape!=(6,) or not np.isfinite(b).all() or np.any(b<0) or np.any(b>1) or np.any(b[3:]<=b[:3]):
        raise ValueError("invalid normalized half-open box")
    if not np.isfinite([margin_mm,max_roi_fraction]).all() or margin_mm<0 or not 0<max_roi_fraction<=1:
        raise ValueError("invalid physical ROI policy")
    n=np.asarray(image.shape); margin=margin_mm/image.spatial.spacing
    lo=np.maximum(0,np.floor(b[:3]*n-margin+1e-6).astype(int))
    hi=np.minimum(n,np.ceil(b[3:]*n+margin-1e-6).astype(int))
    if np.any(hi<=lo): raise ValueError("empty predicted box")
    fraction=float(np.prod(hi-lo)/np.prod(n))
    return lo,hi,fraction,fraction<=max_roi_fraction

def _network(channels,prior):
    import torch
    from torch import nn
    class BoxNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features=nn.Sequential(nn.Conv3d(1,channels,3,stride=2,padding=1),nn.GroupNorm(1,channels),nn.GELU(),
                nn.Conv3d(channels,channels*2,3,stride=2,padding=1),nn.GroupNorm(1,channels*2),nn.GELU(),
                nn.Conv3d(channels*2,channels*4,3,stride=2,padding=1),nn.GroupNorm(1,channels*4),nn.GELU(),
                nn.AdaptiveAvgPool3d((3,3,4)))
            self.head=nn.Sequential(nn.Flatten(),nn.Linear(channels*4*3*3*4,32),nn.GELU(),nn.Linear(32,6))
            p=np.asarray(prior,float)
            lo=np.clip(p[:3],1e-4,1-1e-4)
            rel=np.clip((p[3:]-lo)/(1-lo),1e-4,1-1e-4)
            logits=np.log(np.r_[lo,rel]/(1-np.r_[lo,rel]))
            self.register_buffer("prior_logits",torch.tensor(logits,dtype=torch.float32))
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        def forward(self,x):
            raw=torch.sigmoid(self.head(self.features(x))+self.prior_logits)
            lo=raw[:,:3]; hi=lo+(1-lo)*raw[:,3:]
            return torch.cat((lo,hi),dim=1)
    return BoxNet()

def box_loss(box,target,weight):
    import torch
    from torch.nn import functional as F
    if box.shape!=target.shape or box.ndim!=2 or box.shape[1]!=6 or not torch.isfinite(box).all() or not torch.isfinite(target).all():
        raise ValueError("paired finite normalized boxes required")
    # Penalize a too-late start or too-early end separately. The symmetric
    # loss still discourages overly large boxes.
    missing=torch.cat((F.relu(box[:,:3]-target[:,:3]),F.relu(target[:,3:]-box[:,3:])),dim=1)
    return F.smooth_l1_loss(box,target,beta=.05)+weight*missing.square().mean()

def _development(manifest,policy):
    cases=load_manifest(manifest,verify=False)
    if not all(any(c.split==s for c in cases) for s in ("train","validation","test")):
        raise ValueError("train/validation and untouched test groups required")
    data={"train":[],"validation":[]}; hashes=set()
    for c in cases:
        if c.split=="test": continue
        im,ref=c.load(); key=numeric_image_fingerprint(im)
        if key in hashes: raise ValueError("duplicate development image")
        hashes.add(key)
        data[c.split].append((c,full_field(im,policy["grid"],policy["hu_window"]),canonical_box(ref,reference_box(ref)).astype(np.float32)))
    return data

def _code():
    return {p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name("localization.py"),
           Path(__file__).with_name("contracts.py"),Path(__file__).with_name("dataset.py"))}

def _select_margin(cases,boxes,policy):
    margins=sorted(policy["margins_mm"]); rows=[[] for _ in margins]
    for c,b in zip(cases,boxes):
        im,ref=c.load()
        native=canonical_box(im,b,inverse=True)
        for i,margin in enumerate(margins):
            lo,hi,fraction,size_ok=physical_bounds(im,native,margin_mm=margin,max_roi_fraction=policy["max_roi_fraction"])
            score=coverage(ref,lo,hi)
            rows[i].append({"case":c.id,"coverage":score,"roi_fraction":fraction,
                "passed":bool(size_ok and min(score.values())>=policy["min_coverage"])})
    results=[]
    for margin,outcomes in zip(margins,rows):
        results.append({"margin_mm":margin,"passed":bool(outcomes) and all(r["passed"] for r in outcomes),
                        "mean_roi_fraction":float(np.mean([r["roi_fraction"] for r in outcomes])),"cases":outcomes})
    eligible=[r for r in results if r["passed"]]
    return {"selected_margin_mm":min(eligible,key=lambda r:(r["mean_roi_fraction"],r["margin_mm"]))["margin_mm"] if eligible else None,
            "candidates":results,"passed":bool(eligible)}

def train_localizer(manifest,specification,destination,*,device="cpu",reuse=False):
    """Actual whole-field training; two frozen strategies (prior and learned)."""
    import torch
    policy=json.loads(Path(specification).read_text()); _spec(policy)
    device=resolve_device(device)
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.global-box.v1","dataset_sha256":digest(manifest),"policy":policy,
              "device":device,"torch":str(torch.__version__),"numpy":np.__version__,"code":_code(),"cuda_build":torch.version.cuda,"device_name":torch.cuda.get_device_name(device) if device.startswith("cuda:") else "CPU"}
    if root.is_symlink(): raise ValueError("unsafe localizer root")
    if root.exists():
        if not reuse or root.is_symlink() or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("localizer contract changed or reuse not approved")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    data=_development(manifest,policy)
    lock=root/"TRAIN.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    old=torch.are_deterministic_algorithms_enabled()
    try:
        model_path=root/"model.pt"; receipt_path=root/"training.json"
        prior=np.median(np.stack([r[2] for r in data["train"]]),axis=0).astype(np.float32)
        if receipt_path.exists():
            r=json.loads(receipt_path.read_text())
            if r["contract_sha256"]!=digest(root/"contract.json") or r["model_sha256"]!=digest(model_path) or r["prior_box"]!=prior.tolist():
                raise ValueError("frozen model receipt mismatch")
            saved=json.loads((root/"validation-boxes.json").read_text())
            if r["validation_boxes_sha256"]!=digest(root/"validation-boxes.json") or saved["cases"]!=[c.id for c,_,_ in data["validation"]]:
                raise ValueError("validation cache identity mismatch")
            cases=[c for c,_,_ in data["validation"]]
            actual={"median":_select_margin(cases,[prior]*len(cases),policy),"learned":_select_margin(cases,saved["boxes"],policy)}
            if actual!=r["validation"]: raise ValueError("validation margin receipt differs")
            return r
        if model_path.exists(): raise ValueError("orphan localizer checkpoint")
        torch.use_deterministic_algorithms(True); torch.manual_seed(policy["seed"])
        net=_network(policy["channels"],prior).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=policy["learning_rate"])
        history=[]
        def predict(x): return net(torch.from_numpy(x[None,None]).to(device))
        for ep in range(policy["epochs"]):
            net.train(); losses=[]
            order=np.random.default_rng(np.random.SeedSequence([policy["seed"],ep])).permutation(len(data["train"]))
            for i in order:
                _,x,target=data["train"][int(i)]
                opt.zero_grad(set_to_none=True)
                loss=box_loss(predict(x),torch.from_numpy(target[None]).to(device),policy["undercoverage_weight"])
                if not torch.isfinite(loss): raise ValueError("nonfinite localization loss")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()): raise ValueError("nonfinite localization gradient")
                opt.step(); losses.append(float(loss.detach().cpu()))
            net.eval()
            with torch.inference_mode():
                vals=[float(box_loss(predict(x),torch.from_numpy(y[None]).to(device),policy["undercoverage_weight"]).cpu()) for _,x,y in data["validation"]]
            history.append({"epoch":ep+1,"train_loss":float(np.mean(losses)),"validation_loss":float(np.mean(vals))})
        # Fixed epoch budget; validation only selects the margins, not epochs.
        net.eval()
        with torch.inference_mode(): boxes=[predict(x)[0].cpu().numpy() for _,x,_ in data["validation"]]
        cases=[c for c,_,_ in data["validation"]]
        choices={"median":_select_margin(cases,[prior]*len(cases),policy),
                 "learned":_select_margin(cases,boxes,policy)}
        with tempfile.TemporaryDirectory(prefix=".box-",dir=root) as d:
            path=Path(d)/"model.pt"
            net=net.cpu().eval()
            with torch.inference_mode(): traced=torch.jit.trace(net,torch.zeros(1,1,*policy["grid"]))
            with path.open("xb") as f: torch.jit.save(traced,f)
            os.rename(path,model_path)
        dump_json(root/"validation-boxes.json",{"cases":[c.id for c in cases],"boxes":[b.tolist() for b in boxes]})
        r={"state":"DEVELOPMENT_TRAINED","contract_sha256":digest(root/"contract.json"),
           "model_sha256":digest(model_path),"prior_box":prior.tolist(),"history":history,
           "validation_boxes_sha256":digest(root/"validation-boxes.json"),
           "validation":choices,"scope":"box localization only; not segmentation accuracy"}
        dump_json(receipt_path,r); return r
    finally:
        torch.use_deterministic_algorithms(old); lock.unlink(missing_ok=True)

def predict_localization(image,directory,*,strategy="learned"):
    """A frozen, validation-qualified ROI. No labels or references accepted."""
    import torch
    root=Path(directory)
    c=json.loads((root/"contract.json").read_text()); r=json.loads((root/"training.json").read_text())
    policy=c["policy"]; _spec(policy)
    if c["code"]!=_code() or r["contract_sha256"]!=digest(root/"contract.json") or r["model_sha256"]!=digest(root/"model.pt"):
        raise ValueError("localizer identity mismatch")
    if strategy not in ("median","learned"): raise ValueError("unknown localization strategy")
    v=r["validation"][strategy]
    if not v["passed"] or v["selected_margin_mm"] is None: raise ValueError("no validation-qualified ROI strategy")
    box=r["prior_box"]
    if strategy=="learned":
        model=torch.jit.load(str(root/"model.pt"),map_location="cpu").eval()
        x=full_field(image,policy["grid"],policy["hu_window"])
        with torch.inference_mode(): box=model(torch.from_numpy(x[None,None]))[0].numpy().tolist()
    native=canonical_box(image,box,inverse=True)
    lo,hi,fraction,ok=physical_bounds(image,native,margin_mm=v["selected_margin_mm"],max_roi_fraction=policy["max_roi_fraction"])
    if not ok: raise ValueError("predicted ROI exceeds frozen field-of-view fraction")
    return {"strategy":strategy,"source_sha256":fingerprint(image),"canonical_lps_box":list(box),"native_box":native.tolist(),
            "roi_start_xyz":lo.tolist(),"roi_stop_xyz":hi.tolist(),"roi_fraction":fraction,
            "margin_mm":v["selected_margin_mm"],"model_sha256":r["model_sha256"],
            "scope":"LOCALIZATION_ONLY_REVIEW_REQUIRED"}

def evaluate_localizer(manifest,directory):
    """Score both frozen strategies separately. Never select using test cases."""
    root=Path(directory)
    c=json.loads((root/"contract.json").read_text()); r=json.loads((root/"training.json").read_text())
    if c["dataset_sha256"]!=digest(manifest) or r["contract_sha256"]!=digest(root/"contract.json") or c["code"]!=_code() or digest(root/"model.pt")!=r["model_sha256"] or digest(root/"validation-boxes.json")!=r["validation_boxes_sha256"]:
        raise ValueError("localizer source identity mismatch")
    # Recompute complete numeric-duplicate audit before independent scoring.
    test=[case for case in load_manifest(manifest) if case.split=="test"]
    if not test: raise ValueError("missing test cases")
    # Recompute selection using saved validation predictions; no test-derived tuning.
    val=[case for case in load_manifest(manifest,verify=False) if case.split=="validation"]
    saved=json.loads((root/"validation-boxes.json").read_text())
    if saved["cases"]!=[case.id for case in val] or len(saved["boxes"])!=len(val): raise ValueError("validation split mismatch")
    actual={"median":_select_margin(val,[r["prior_box"]]*len(val),c["policy"]),
            "learned":_select_margin(val,saved["boxes"],c["policy"])}
    if actual!=r["validation"]: raise ValueError("validation margin receipt differs")
    models={}
    for name in ("median","learned"):
        rows=[]
        for case in test:
            im,ref=case.load()
            try:
                cache=root/"test-predictions"; cache.mkdir(exist_ok=True)
                file=cache/f"{name}-{case.id}.json"
                if file.exists():
                    q=json.loads(file.read_text())
                    if q["source_sha256"]!=fingerprint(im) or q["model_sha256"]!=r["model_sha256"] or q["strategy"]!=name or not r["validation"][name]["passed"] or q["margin_mm"]!=r["validation"][name]["selected_margin_mm"]:
                        raise ValueError("cached prediction identity differs")
                    if name=="median" and q["canonical_lps_box"]!=r["prior_box"]: raise ValueError("median prior changed")
                    native=canonical_box(im,q["canonical_lps_box"],inverse=True)
                    lo,hi,frac,ok=physical_bounds(im,native,margin_mm=q["margin_mm"],max_roi_fraction=c["policy"]["max_roi_fraction"])
                    if not ok or q["native_box"]!=native.tolist() or q["roi_start_xyz"]!=lo.tolist() or q["roi_stop_xyz"]!=hi.tolist() or q["roi_fraction"]!=frac:
                        raise ValueError("cached box geometry differs")
                else:
                    q=predict_localization(im,root,strategy=name)
                    dump_json(file,q)
                score=coverage(ref,q["roi_start_xyz"],q["roi_stop_xyz"])
                rows.append({"case":case.id,"coverage":score,"roi_fraction":q["roi_fraction"],
                            "passed":min(score.values())>=c["policy"]["min_coverage"]})
            except ValueError as exc:
                rows.append({"case":case.id,"passed":False,"reason":str(exc)})
        models[name]={"passed":all(v["passed"] for v in rows),"cases":rows}
    result={"state":"SCORED_LOCALIZATION_ONLY","contract_sha256":digest(root/"contract.json"),
            "case_count":len(test),"models":models,
            "scope":"independent crop coverage and volume; no TL/FL segmentation Dice or clinical approval"}
    path=root/"test-result.json"
    if path.exists():
        if json.loads(path.read_text())!=result: raise ValueError("existing localization result differs")
    else: dump_json(path,result)
    return result
