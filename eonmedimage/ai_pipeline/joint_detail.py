"""Joint two-scale detail segmentation with explicit tear instance supervision.

The coarse branch is differentiable and feeds the fine branch on the same
candidate-derived ROI. This is not global CTA localization or clinical
tear detection. Only exhaustive, untruncated tear labels supervise instances.
"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from ..exchange.bundle import digest,dump_json
from ..preprocessing import crop,resample_to
from .contracts import aligned,fingerprint,resolve_device
from .detail_development import check as check_detail
from .partial_data import development,load_case
from .partial_training import DissectionNet,partial_loss
from .multiscale import VascularMultiScaleNet
from .thin_instances import plan_detail_rois
from .cascade import _grid

SCHEMA="eonmedimage.ai.joint-detail.v1"


class JointDetailNet(nn.Module):
    def __init__(self,channels,coarse_factor):
        super().__init__()
        if type(channels) is not int or not 4<=channels<=32 or type(coarse_factor) is not int or coarse_factor not in (2,4):
            raise ValueError("bounded explicit detail architecture required")
        self.factor=coarse_factor
        self.coarse=DissectionNet(channels)
        self.fine=VascularMultiScaleNet(7,channels=channels,input_channels=8,dilations=(1,2,4),thin_head=True)
        self.center=nn.Conv3d(channels,1,1)
        self.offset=nn.Conv3d(channels,3,1)

    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=1 or min(x.shape[2:])<2:
            raise ValueError("N,1,X,Y,Z detail input required")
        shape=x.shape[2:]
        small=tuple(max(2,math.ceil(n/self.factor)) for n in shape)
        lo=F.interpolate(x,size=small,mode="trilinear",align_corners=False)
        coarse=F.interpolate(self.coarse(lo),size=shape,mode="trilinear",align_corners=False)
        stem=self.fine.stem(torch.cat([x,coarse.softmax(1)],1))
        feature=self.fine.fuse(torch.cat([stem,*[m(stem) for m in self.fine.branches]],1))+stem
        fine=self.fine.head(feature)+self.fine.detail(stem)
        return {"fine":fine,"coarse":coarse,"center":self.center(feature),"offset_mm":self.offset(feature)}


def instance_targets(labels,*,exhaustive,sigma_mm,max_voxels,max_instances):
    if (labels.kind!="label" or type(exhaustive) is not bool
            or type(max_voxels) is not int or max_voxels<1 or math.prod(labels.shape)>max_voxels
            or type(max_instances) is not int or not 1<=max_instances<=512
            or type(sigma_mm) not in (int,float) or not math.isfinite(sigma_mm) or sigma_mm<=0):
        raise ValueError("explicit bounded tear annotation policy required")
    shape=labels.shape
    mask=labels.data==4
    if not exhaustive:
        return {"state":"NONEXHAUSTIVE","instances":0}
    ids,n=ndi.label(mask,ndi.generate_binary_structure(3,1))
    if n>max_instances:
        raise ValueError("tear component count exceeds instance budget")
    if any(np.take(mask,i,axis=ax).any() for ax in range(3) for i in (0,-1)):
        return {"state":"CLIPPED_INSTANCE","instances":n}
    heat=np.zeros(shape,np.float32)
    offset=np.zeros((3,*shape),np.float32)
    spacing=labels.spatial.spacing
    for k,box in enumerate(ndi.find_objects(ids),1):
        points=np.argwhere(ids[box]==k)
        points+=np.array([s.start for s in box])
        center=points.mean(0)
        delta=(center-points)*spacing
        offset[(slice(None),*points.T)]=delta.T
        radius=np.ceil(3*sigma_mm/spacing)
        lo=np.maximum(np.floor(center-radius),0).astype(int)
        hi=np.minimum(np.ceil(center+radius)+1,shape).astype(int)
        sl=tuple(slice(a,b) for a,b in zip(lo,hi))
        grid=np.ogrid[sl]
        d2=sum(((v-c)*s)**2 for v,c,s in zip(grid,center,spacing))
        heat[sl]=np.maximum(heat[sl],np.exp(-d2/(2*sigma_mm**2)).astype(np.float32))
    return {"state":"EXHAUSTIVE_UNCLIPPED","instances":n,"center":heat,
            "offset_mm":offset,"mask":mask}


def objective(out,y,ex,targets,policy):
    z=out["fine"]
    base=partial_loss(z,y,ex,dice_weight=policy["dice_weight"],thin_weight=policy["thin_weight"])
    coarse=partial_loss(out["coarse"],y,ex,dice_weight=policy["dice_weight"],thin_weight=policy["thin_weight"])
    center=out["center"].sum()*0.; offset=out["offset_mm"].sum()*0.
    if targets["state"]=="EXHAUSTIVE_UNCLIPPED":
        heat=torch.from_numpy(targets["center"][None,None]).to(z.device)
        center=F.binary_cross_entropy_with_logits(out["center"].float(),heat,
                    pos_weight=torch.tensor(policy["center_pos_weight"],device=z.device))
        mask=torch.from_numpy(targets["mask"][None]).to(z.device)
        if mask.any():
            truth=torch.from_numpy(targets["offset_mm"][None]).to(z.device)
            offset=F.smooth_l1_loss(out["offset_mm"].float().movedim(1,-1)[mask],
                                   truth.movedim(1,-1)[mask])
    loss=base+policy["coarse_weight"]*coarse+policy["center_weight"]*center+policy["offset_weight"]*offset
    if not torch.isfinite(loss):
        raise ValueError("nonfinite joint detail objective")
    return loss,{"fine":float(base.detach()),"coarse":float(coarse.detach()),
                 "center":float(center.detach()),"offset":float(offset.detach())}


def decode_instances(labels,center_logits,offset_mm,*,min_center_probability,nms_mm,
                     max_assignment_mm,max_voxels,max_peaks,max_instances):
    """Assign predicted tear voxels to predicted centers in voxel-axis mm.

    Unassigned voxels remain zero. No component filtering or inferred approval.
    """
    if (labels.kind!="label" or type(max_voxels) is not int or math.prod(labels.shape)>max_voxels
            or any(type(v) is not int or v<1 for v in (max_peaks,max_instances))
            or max_instances>512 or max_peaks>100000
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0
                   for v in (min_center_probability,nms_mm,max_assignment_mm))
            or min_center_probability>=1):
        raise ValueError("explicit instance decoding policy required")
    c=np.asarray(center_logits); o=np.asarray(offset_mm)
    if c.shape!=labels.shape or o.shape!=(3,*labels.shape) or not np.isfinite(c).all() or not np.isfinite(o).all():
        raise ValueError("aligned finite instance head outputs required")
    prob=expit(c)
    peaks=np.argwhere((prob>=min_center_probability)&(prob==ndi.maximum_filter(prob,size=3,mode="nearest")))
    if len(peaks)>max_peaks:
        raise ValueError("instance peak budget exceeded; do not silently prune")
    values=prob[tuple(peaks.T)]
    order=np.lexsort((peaks[:,2],peaks[:,1],peaks[:,0],-values))
    spacing=labels.spatial.spacing
    chosen=[]
    for i in order:
        p=peaks[i]
        if chosen and np.any(np.linalg.norm((np.asarray(chosen)-p)*spacing,axis=1)<nms_mm):
            continue
        if len(chosen)==max_instances:
            raise ValueError("instance center budget exceeded")
        chosen.append(p)
    result=np.zeros(labels.shape,np.uint32)
    vox=np.argwhere(labels.data==4)
    assigned=0
    if chosen and len(vox):
        centers=np.asarray(chosen)*spacing
        predicted=vox*spacing+o[(slice(None),*vox.T)].T
        if not np.isfinite(predicted).all():
            raise ValueError("nonfinite predicted center coordinates")
        distance,index=cKDTree(centers).query(predicted)
        good=distance<=max_assignment_mm
        result[tuple(vox[good].T)]=index[good]+1
        assigned=int(good.sum())
    return labels.with_data(result,"label"),{"centers_lps_mm":[labels.spatial.world(p).tolist() for p in chosen],
             "assigned_tear_voxels":assigned,"unassigned_tear_voxels":len(vox)-assigned,
             "scope":"candidate instance IDs within one ROI; no clinical or cross-ROI identity claim"}


def fuse_proposals(image,coarse,regions,*,target_ids=(3,4),max_voxels):
    """Fuse native-grid local candidates conservatively; never overwrite coarse."""
    coarse=aligned(image,coarse)
    if (type(max_voxels) is not int or math.prod(image.shape)>max_voxels
            or not target_ids or not set(target_ids)<={3,4}):
        raise ValueError("explicit bounded thin-target fusion required")
    proposal=np.zeros(image.shape,np.uint8)
    covered=np.zeros(image.shape,bool); conflict=np.zeros(image.shape,bool)
    for row,local in regions:
        lo,hi=row["start_xyz"],row["stop_xyz"]
        native=crop(image,lo,hi)
        local=aligned(native,local)
        if not set(map(int,np.unique(local.data)))<=set(range(7)):
            raise ValueError("unknown local label")
        sl=tuple(slice(a,b) for a,b in zip(lo,hi))
        value=np.where(np.isin(local.data,target_ids),local.data,0).astype(np.uint8)
        prev=proposal[sl]; seen=covered[sl]
        conflict[sl]|=seen&(prev!=value)
        prev[~seen]=value[~seen]
        seen[:]=True
    conflict|=(proposal!=0)&(coarse.data!=0)&(proposal!=coarse.data)
    proposal[conflict]=0
    return image.with_data(proposal,"label"),image.with_data(conflict,"mask"),{
        "coarse_sha256":fingerprint(coarse),"covered_voxels":int(covered.sum()),
        "conflict_voxels":int(conflict.sum()),"proposal_voxels":int(np.count_nonzero(proposal)),
        "scope":"addition candidates only; conflicts abstain; original prediction unchanged"}


def _read(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(path.read_text(encoding="utf-8"))


def train(spec_path,destination):
    sha=digest(spec_path); p=_read(spec_path)
    keys={"schema","detail_root","detail_receipt_sha256","device","channels","coarse_factor",
          "epochs","learning_rate","mean","std","seed","max_case_voxels","max_instances",
          "sigma_mm","center_pos_weight","coarse_weight","center_weight","offset_weight",
          "dice_weight","thin_weight","min_instance_train_groups"}
    if (set(p)!=keys or p["schema"]!=SCHEMA
            or type(p["epochs"]) is not int or not 1<=p["epochs"]<=10000
            or type(p["seed"]) is not int or not 0<=p["seed"]<2**32
            or type(p["max_case_voxels"]) is not int or not 1<=p["max_case_voxels"]<=2000000
            or type(p["max_instances"]) is not int or not 1<=p["max_instances"]<=512
            or type(p["min_instance_train_groups"]) is not int or p["min_instance_train_groups"]<1
            or any(type(p[k]) not in (int,float) or not math.isfinite(p[k]) for k in (
                "learning_rate","mean","std","sigma_mm","center_pos_weight","coarse_weight",
                "center_weight","offset_weight","dice_weight","thin_weight"))
            or min(p[k] for k in ("learning_rate","std","sigma_mm","center_pos_weight","coarse_weight",
                                  "center_weight","offset_weight"))<=0
            or min(p["dice_weight"],p["thin_weight"])<0):
        raise ValueError("explicit bounded joint detail training policy required")
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    data=Path(p["detail_root"])
    receipt=check_detail(data,p["detail_receipt_sha256"])
    if receipt["state"]!="READY_NOT_TRAINED":
        raise ValueError("ready candidate-derived detail dataset required")
    cases,flags,coverage=development(data/"dataset.json",data/"declaration.json",p["max_case_voxels"])
    def targets(case,labels):
        return instance_targets(labels,exhaustive=flags[case.id][4],sigma_mm=p["sigma_mm"],
                           max_voxels=p["max_case_voxels"],max_instances=p["max_instances"])
    groups=set(); annotation_status={}
    for case in cases:
        image,ref=load_case(case)
        if min(image.shape)<2:
            raise ValueError("detail ROI too small for joint model")
        t=targets(case,ref)
        annotation_status[case.id]={"state":t["state"],"instances":t["instances"]}
        if case.split=="train" and t["state"]=="EXHAUSTIVE_UNCLIPPED" and t["instances"]:
            groups.add(case.group)
    if len(groups)<p["min_instance_train_groups"]:
        raise ValueError("insufficient exhaustive unclipped tear training groups")
    device=resolve_device(p["device"]); torch.manual_seed(p["seed"])
    model=JointDetailNet(p["channels"],p["coarse_factor"]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=p["learning_rate"])
    best=math.inf; saved=None; history=[]
    for epoch in range(1,p["epochs"]+1):
        row={"epoch":epoch}
        for split in ("train","validation"):
            training=split=="train"; model.train(training)
            values=[]; terms=[]; supervised_instances=0
            for case in (c for c in cases if c.split==split):
                image,ref=load_case(case)
                x=((image.data.astype(np.float64)-p["mean"])/p["std"]).astype(np.float32)
                if not np.isfinite(x).all():
                    raise ValueError("nonfinite normalized input")
                x=torch.from_numpy(x[None,None]).to(device)
                y=torch.from_numpy(ref.data.astype(np.int64)[None]).to(device)
                ex=torch.tensor([flags[case.id]],dtype=torch.bool,device=device)
                if training:
                    opt.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    out=model(x)
                    if training:
                        t=targets(case,ref)
                        loss,detail=objective(out,y,ex,t,p)
                        terms.append(detail)
                        if t["state"]=="EXHAUSTIVE_UNCLIPPED":
                            supervised_instances+=t["instances"]
                        loss.backward()
                        if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in model.parameters()):
                            raise ValueError("nonfinite joint detail gradient")
                        opt.step()
                        if any(not torch.isfinite(v).all() for v in model.parameters()):
                            raise ValueError("nonfinite detail weights")
                    else:
                        loss=partial_loss(out["fine"],y,ex,dice_weight=0.,thin_weight=0.)
                values.append(float(loss.detach()))
            if not values or not np.isfinite(values).all():
                raise ValueError("invalid detail split objective")
            row[split+"_loss"]=float(np.mean(values))
            if training:
                row["optimizer_updates"]=len(values)
                row["supervised_tear_instances"]=supervised_instances
                row["objective_means"]={k:float(np.mean([t[k] for t in terms])) for k in terms[0]}
        history.append(row)
        if row["validation_loss"]<best:
            best=row["validation_loss"]
            saved={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if digest(spec_path)!=sha or check_detail(data,p["detail_receipt_sha256"])!=receipt:
        raise ValueError("detail study inputs changed")
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".joint-detail-",dir=root.parent) as tmp:
        stage=Path(tmp)/"run"; stage.mkdir()
        torch.save(saved,stage/"model.pt")
        r={"schema":SCHEMA+".receipt","state":"TRAINED_DETAIL_NOT_HELD_OUT_QUALIFIED",
           "spec_sha256":sha,"detail_receipt_sha256":p["detail_receipt_sha256"],"policy":p,
           "history":history,"best_validation_ce":best,"positive_group_coverage":coverage,
           "unclipped_instance_train_groups":len(groups),"annotation_status":annotation_status,
           "asset_sha256":digest(stage/"model.pt"),
           "implementation_sha256":{k:digest(Path(__file__).parent/k) for k in (
               "joint_detail.py","partial_training.py","multiscale.py","detail_development.py","partial_data.py")},
           "scope":"joint two-scale ROI development optimization; not global localization or held-out instance accuracy"}
        dump_json(stage/"receipt.json",r)
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        os.rename(stage,root)
    return r


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("output")
    a=p.parse_args(argv)
    print(json.dumps(train(a.spec,a.output),allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
