"""Local physical-grid editing of an original segmentation candidate.

Edits are explicit guarded spherical voxel brushes. Original evidence is
never mutated. Preview and proposal are not an anatomical review.
"""
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume,write_volume
from .contracts import aligned,fingerprint,ModelSpec
from .evidence import check_evidence,review_existing
from .qualification import check_review_chain


def load(original,sha,*,max_voxels):
    root=Path(original)
    if root.is_symlink() or digest(root/"manifest.json")!=sha:
        raise ValueError("pinned original evidence differs")
    report=check_evidence(root)
    run=json.loads((root/"run.json").read_text())
    if run.get("parent_evidence_sha256") is not None or (root/"review.json").exists():
        raise ValueError("original unreviewed evidence required")
    image=read_volume(root/"input.npz")
    labels=aligned(image,read_volume(root/"prediction.npz","label"))
    if type(max_voxels) is not int or max_voxels<1 or math.prod(image.shape)>max_voxels:
        raise ValueError("editor volume exceeds explicit voxel budget")
    return image,labels,ModelSpec(**run["model"])


def edit(labels,ops,allowed,*,max_changed_voxels):
    if (labels.kind!="label" or type(max_changed_voxels) is not int or max_changed_voxels<1
            or not isinstance(ops,list) or not 1<=len(ops)<=256):
        raise ValueError("explicit bounded edit operations required")
    out=labels.data.astype(np.uint32,copy=True); rows=[]; total=0
    for op in ops:
        if (set(op)!={"center_lps_mm","radius_mm","from","to"}
                or not isinstance(op["center_lps_mm"],list) or len(op["center_lps_mm"])!=3
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in op["center_lps_mm"])
                or type(op["radius_mm"]) not in (int,float) or not math.isfinite(op["radius_mm"])
                or op["radius_mm"]<=0 or any(type(op[k]) is not int or op[k] not in allowed for k in ("from","to"))
                or op["from"]==op["to"]):
            raise ValueError("explicit guarded physical brush required")
        center=labels.spatial.index(op["center_lps_mm"])
        if np.any(center<0) or np.any(center>np.array(labels.shape)-1):
            raise ValueError("brush center outside native voxel centers")
        extent=op["radius_mm"]/labels.spatial.spacing
        lo=np.maximum(np.floor(center-extent),0).astype(int)
        hi=np.minimum(np.ceil(center+extent)+1,labels.shape).astype(int)
        sl=tuple(slice(a,b) for a,b in zip(lo,hi))
        grid=np.ogrid[sl]
        within=sum(((a-c)*s)**2 for a,c,s in zip(grid,center,labels.spatial.spacing))<=op["radius_mm"]**2
        v=out[sl]; mask=within&(v==op["from"]); count=int(mask.sum())
        if not count:
            raise ValueError("brush changes no matching voxels")
        total+=count
        if total>max_changed_voxels:
            raise ValueError("edit budget exceeded")
        v[mask]=op["to"]
        rows.append({**op,"changed_voxels":count,"other_label_voxels_preserved":int(within.sum())-count,
                     "clipped_at_source":bool(np.any(center-extent<0) or np.any(center+extent>np.array(labels.shape)-1))})
    return labels.with_data(out,"label"),{"operations":rows,"operation_voxel_edits":total,
        "net_changed_voxels":int(np.count_nonzero(out!=labels.data)),
        "scope":"unreviewed explicit edits; voxel centers in native LPS geometry"}


def overlay(image,labels,*,axis,index,window):
    aligned(image,labels)
    if (type(axis) is not int or axis not in (0,1,2) or type(index) is not int or not 0<=index<image.shape[axis]
            or len(window)!=2 or not np.isfinite(window).all() or window[0]>=window[1]):
        raise ValueError("explicit native axis, slice and intensity window required")
    raw=np.take(image.data,index,axis=axis).T
    seg=np.take(labels.data,index,axis=axis).T
    gray=np.clip((raw.astype(float)-window[0])/(window[1]-window[0]),0,1)
    rgb=np.repeat((255*gray).astype(np.uint8)[...,None],3,axis=-1)
    palette=np.array([[0,0,0],[255,90,70],[70,145,255],[245,205,45],[220,85,220],[60,200,130],[230,150,50]],np.uint8)
    for k in np.unique(seg):
        if k:
            mask=seg==k
            rgb[mask]=(.55*rgb[mask]+.45*palette[1+(int(k)-1)%6]).astype(np.uint8)
    return rgb


def publish(original,sha,ops,destination,*,max_voxels,max_changed_voxels):
    _,labels,spec=load(original,sha,max_voxels=max_voxels)
    updated,report=edit(labels,ops,{0,*spec.labels},max_changed_voxels=max_changed_voxels)
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".editor-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"proposal"; stage.mkdir()
        write_volume(updated,stage/"labels.npz")
        r={"schema":"eonmedimage.ai.edit-proposal.v1","original_sha256":sha,
           "before":fingerprint(labels),"after":fingerprint(updated),"asset_sha256":digest(stage/"labels.npz"),
           "max_voxels":max_voxels,"max_changed_voxels":max_changed_voxels,"edits":report}
        dump_json(stage/"receipt.json",r)
        if digest(Path(original)/"manifest.json")!=sha or dest.exists() or dest.is_symlink():
            raise ValueError("original or output changed")
        os.rename(stage,dest)
    return r


def verify(original,proposal,receipt_sha256):
    root=Path(proposal)
    if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()) or digest(root/"receipt.json")!=receipt_sha256:
        raise ValueError("pinned edit proposal differs")
    r=json.loads((root/"receipt.json").read_text())
    if r["schema"]!="eonmedimage.ai.edit-proposal.v1" or r["asset_sha256"]!=digest(root/"labels.npz"):
        raise ValueError("proposal assets differ")
    _,labels,spec=load(original,r["original_sha256"],max_voxels=r["max_voxels"])
    ops=[{k:v[k] for k in ("center_lps_mm","radius_mm","from","to")} for v in r["edits"]["operations"]]
    actual,report=edit(labels,ops,{0,*spec.labels},max_changed_voxels=r["max_changed_voxels"])
    if (report!=r["edits"] or fingerprint(labels)!=r["before"] or fingerprint(actual)!=r["after"]
            or fingerprint(aligned(labels,read_volume(root/"labels.npz","label")))!=r["after"]):
        raise ValueError("independently replayed edit differs")
    return actual,r


def accept(original,proposal,receipt_sha256,destination,*,approved):
    if approved is not True:
        raise ValueError("explicit separate operator review required")
    actual,_=verify(original,proposal,receipt_sha256)
    out=review_existing(original,actual,destination,approved=True)
    return check_review_chain(original,out)
