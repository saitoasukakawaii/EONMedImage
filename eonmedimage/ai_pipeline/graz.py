"""Explicit, pinned public Graz type-B CTA import. No inference ROI from labels.

Source: Mayer et al., Sci Data 11,596 (2024), doi:10.1038/s41597-024-03284-2.
CC BY 4.0, doi:10.6084/m9.figshare.22269091.v1. Local download only.
This cohort contains TL and FL annotations, NOT flap, tear or thrombus labels.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.request import Request,urlopen
import numpy as np
from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume,write_volume
from .dataset import load_manifest

REPO="https://huggingface.co/datasets/MedOtter/Aortic-Dissection-Graz"
API="https://huggingface.co/api/datasets/MedOtter/Aortic-Dissection-Graz"
REV="9362798dc223dcddb3b7db3701fb4301eba2cc5f"

def _metadata(case):
    with urlopen(Request(f"{API}/tree/{REV}/dataset/cta{case:02d}s",
                         headers={"User-Agent":"EONMedImage/1"}),timeout=120) as f:
        data=f.read(1_000_001)
    if len(data)>1_000_000: raise ValueError("metadata exceeds limit")
    return {Path(r["path"]).name:r for r in json.loads(data)}

def _download(case,name,record,destination,max_bytes):
    size=record.get("size")
    lfs=record.get("lfs") or {}
    sha=lfs.get("oid") or lfs.get("sha256")
    if type(size)is not int or not 0<size<=max_bytes or not isinstance(sha,str) or not re.fullmatch("[0-9a-f]{64}",sha):
        raise ValueError("public object lacks pinned size/SHA256 or exceeds byte budget")
    url=f"{REPO}/resolve/{REV}/dataset/cta{case:02d}s/{name}"
    h=hashlib.sha256(); count=0
    with urlopen(Request(url,headers={"User-Agent":"EONMedImage/1"}),timeout=120) as f, destination.open("xb") as out:
        while True:
            chunk=f.read(1024*1024)
            if not chunk: break
            count+=len(chunk)
            if count>size: raise ValueError("download exceeds pinned size")
            h.update(chunk); out.write(chunk)
    if count!=size or h.hexdigest()!=sha: raise ValueError("public object checksum mismatch")
    return sha

def validate_splits(splits):
    if not isinstance(splits,dict) or set(splits)!={"train","validation","test"}:
        raise ValueError("explicit train/validation/test lists required")
    all_ids=[]
    for split,ids in splits.items():
        if not isinstance(ids,list) or any(type(i)is not int or not 1<=i<=40 for i in ids):
            raise ValueError("Graz case IDs must be integers 1..40")
        all_ids.extend(ids)
    if not all_ids or len(set(all_ids))!=len(all_ids): raise ValueError("empty selection or case leakage")
    return [(split,i) for split,ids in splits.items() for i in ids]

def merge_lumina(src,tl,fl,*,overlap_policy):
    if overlap_policy not in ("reject","true_lumen_wins"):
        raise ValueError("explicit overlap policy required")
    for v in (tl,fl):
        if v.kind!="mask" or v.shape!=src.shape or not v.spatial.same(src.spatial) or not v.data.any():
            raise ValueError("nonempty binary mask on the exact CTA grid required")
    overlap=int(np.count_nonzero(tl.data&fl.data))
    if overlap and overlap_policy=="reject": raise ValueError("overlapping source masks")
    data=np.zeros(src.shape,np.uint8); data[fl.data.astype(bool)]=2; data[tl.data.astype(bool)]=1
    if not np.any(data==2): raise ValueError("overlap policy eliminated false lumen")
    return src.with_data(data,"label"),overlap

def import_graz(splits,destination,*,overlap_policy,max_image_bytes=350_000_000,
                max_mask_bytes=20_000_000,max_voxels=180_000_000,
                _metadata_fn=_metadata,_download_fn=_download):
    """Download only explicitly selected cases; hash before decode, never publish.

    Dependency injection is private and used for synthetic contract tests.
    The CLI always uses the pinned public source.
    """
    cases=validate_splits(splits)
    if overlap_policy not in ("reject","true_lumen_wins") or any(type(x)is not int or x<=0 for x in (max_image_bytes,max_mask_bytes,max_voxels)):
        raise ValueError("positive limits and explicit overlap policy required")
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    rows=[]; provenance=[]
    with tempfile.TemporaryDirectory(prefix=".eon-graz-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"dataset"; stage.mkdir()
        for split,i in cases:
            stem=f"cta{i:02d}s"; key=f"Graz_{i:02d}"
            folder=stage/key; folder.mkdir()
            names=(f"{stem}.nrrd",f"truelumen{i:02d}.seg.nrrd",f"falselumen{i:02d}.seg.nrrd")
            metadata=_metadata_fn(i); hashes={}
            for name,limit in zip(names,(max_image_bytes,max_mask_bytes,max_mask_bytes)):
                p=folder/name
                hashes[name]=_download_fn(i,name,metadata[name],p,limit)
                if digest(p)!=hashes[name]: raise ValueError("downloaded asset differs from reported hash")
            # SimpleITK header preflight bounds decoded size before loading arrays.
            import SimpleITK as sitk
            for name in names:
                reader=sitk.ImageFileReader(); reader.SetFileName(str(folder/name)); reader.ReadImageInformation()
                if reader.GetDimension()!=3 or reader.GetNumberOfComponents()!=1 or np.prod(reader.GetSize(),dtype=np.int64)>max_voxels:
                    raise ValueError("public image exceeds decoded volume budget or is not scalar 3D")
            src=read_volume(folder/names[0])
            tl=read_volume(folder/names[1],"mask"); fl=read_volume(folder/names[2],"mask")
            ref,overlap=merge_lumina(src,tl,fl,overlap_policy=overlap_policy)
            out=folder/"reference.nrrd"; write_volume(ref,out)
            rows.append({"id":key,"group":key,"split":split,"image":f"{key}/{names[0]}",
                         "reference":f"{key}/reference.nrrd","image_sha256":hashes[names[0]],"reference_sha256":digest(out)})
            provenance.append({"case":key,"source_files":hashes,"overlap_voxels":overlap,
                               "overlap_policy":overlap_policy,"labels":{"1":"true_lumen","2":"false_lumen"}})
            del src,tl,fl,ref
        dump_json(stage/"dataset.json",{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
        load_manifest(stage/"dataset.json",verify=False)
        dump_json(stage/"source.json",{"schema":"eonmedimage.ai.graz.v1","source_revision":REV,
            "paper":"10.1038/s41597-024-03284-2","data_doi":"10.6084/m9.figshare.22269091.v1",
            "license":"CC-BY-4.0","cases":provenance,
            "scope":"full CTA and TL/FL reference only; not flap/tear/thrombus ground truth"})
        if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
        os.rename(stage,dest)
    return dest
