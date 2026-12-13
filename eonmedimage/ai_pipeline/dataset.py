"""Local grouped research datasets with explicit case identities and SHA256.

The operator supplies pseudonymous groups, normally one group per patient.
This module checks group separation, not whether group assignments are truthful.
Never commit manifests, file hashes, patient identifiers or medical data.
"""
from dataclasses import dataclass
import json
import re
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest
from ..io.volume import read_volume,write_volume
from .contracts import aligned,fingerprint

_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_SHA = re.compile(r"[0-9a-f]{64}")

@dataclass(frozen=True)
class Case:
    id: str
    group: str
    split: str
    image: Path
    reference: Path
    image_sha256: str
    reference_sha256: str

    def load(self):
        for path,expected in ((self.image,self.image_sha256),(self.reference,self.reference_sha256)):
            if not path.is_file() or path.is_symlink() or digest(path)!=expected:
                raise ValueError("case asset missing or SHA256 mismatch")
        src=read_volume(self.image)
        ref=aligned(src,read_volume(self.reference,"label"))
        if not ref.data.any():
            raise ValueError("empty reference")
        return src,ref

def _relative(root,value):
    p=Path(value)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError("dataset paths must be relative to the local manifest")
    out=root/p
    for q in (out,*out.parents):
        if q==root: break
        if q.is_symlink(): raise ValueError("dataset symlink forbidden")
    if not out.resolve().is_relative_to(root.resolve()):
        raise ValueError("dataset path escape")
    return out

def load_manifest(path,*,verify=True):
    path=Path(path).resolve(strict=True)
    doc=json.loads(path.read_text(encoding="utf-8"))
    if set(doc)!={"schema","cases"} or doc["schema"]!="eonmedimage.ai.dataset.v1" or not isinstance(doc["cases"],list) or not doc["cases"]:
        raise ValueError("unsupported or empty dataset manifest")
    cases=[]; ids=set(); groups={}; images={}; content={}
    for row in doc["cases"]:
        if set(row)!={"id","group","split","image","reference","image_sha256","reference_sha256"}:
            raise ValueError("unexpected dataset case fields")
        i,g,s=row["id"],row["group"],row["split"]
        if not isinstance(i,str) or not isinstance(g,str) or not _ID.fullmatch(i) or not _ID.fullmatch(g) or i in ids or s not in ("train","validation","test"):
            raise ValueError("invalid case ID, group or split")
        if g in groups and groups[g]!=s: raise ValueError("group leakage across splits")
        groups[g]=s; ids.add(i)
        for k in ("image_sha256","reference_sha256"):
            if not isinstance(row[k],str) or not _SHA.fullmatch(row[k]):
                raise ValueError("explicit lowercase SHA256 required")
        if row["image_sha256"] in images:
            raise ValueError("duplicate image bytes in dataset")
        images[row["image_sha256"]]=i
        c=Case(i,g,s,_relative(path.parent,row["image"]),_relative(path.parent,row["reference"]),row["image_sha256"],row["reference_sha256"])
        if c.image==c.reference: raise ValueError("image and reference must be different files")
        if verify:
            src,ref=c.load()
            # Detect identical numeric arrays despite container format or dtype.
            key=fingerprint(src.with_data(src.data.astype(np.float64),"intensity"))
            if key in content: raise ValueError("duplicate image content in dataset")
            content[key]=i
        cases.append(c)
    return tuple(cases)

def export_nnunet(manifest,destination,*,dataset_id,name,labels,channel_name):
    """Write a single-channel nnU-Net v2 dataset and explicit fold split.

    Train and validation are exported under imagesTr/labelsTr; test images
    go to imagesTs. Test reference labels remain in the original dataset.
    The fold file must be copied to the preprocessed dataset directory after
    nnUNetv2_plan_and_preprocess. No training is claimed by this export.
    """
    import os,tempfile
    from ..exchange.bundle import dump_json
    cases=load_manifest(manifest)
    if type(dataset_id) is not int or not 1<=dataset_id<=999 or not isinstance(name,str) or not _ID.fullmatch(name):
        raise ValueError("explicit valid nnU-Net dataset ID and name required")
    if not isinstance(channel_name,str) or not channel_name.strip() or not isinstance(labels,dict) or labels.get("background")!=0 or any(not isinstance(k,str) or not k or type(v)is not int for k,v in labels.items()) or sorted(labels.values())!=list(range(len(labels))) or len(labels)<2:
        raise ValueError("explicit contiguous nnU-Net labels including background=0 required")
    if not all(any(c.split==s for c in cases) for s in ("train","validation","test")):
        raise ValueError("train, validation and held-out test required")
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eon-nnunet-",dir=dest.parent) as d:
        stage=Path(d)/"export"; stage.mkdir()
        raw=stage/f"Dataset{dataset_id:03d}_{name}"; raw.mkdir()
        for folder in ("imagesTr","labelsTr","imagesTs"): (raw/folder).mkdir()
        seen=set(); train=[]; val=[]
        for c in cases:
            src,ref=c.load()
            ids=set(map(int,np.unique(ref.data)))
            if not ids<=set(labels.values()): raise ValueError("reference contains undeclared label")
            if c.split=="test":
                write_volume(src,raw/"imagesTs"/f"{c.id}_0000.nii.gz")
            else:
                write_volume(src,raw/"imagesTr"/f"{c.id}_0000.nii.gz")
                write_volume(ref.with_data(ref.data.astype(np.uint32),"label"),raw/"labelsTr"/f"{c.id}.nii.gz")
                (train if c.split=="train" else val).append(c.id)
                if c.split=="train": seen|=ids
        if not (set(labels.values())-{0})<=seen: raise ValueError("training split missing foreground class")
        dump_json(raw/"dataset.json",{"channel_names":{"0":channel_name},"labels":labels,
            "numTraining":len(train)+len(val),"file_ending":".nii.gz"})
        dump_json(stage/"splits_final.json",[{"train":train,"val":val}])
        dump_json(stage/"receipt.json",{"schema":"eonmedimage.ai.nnunet_export.v1","dataset_manifest_sha256":digest(manifest),
            "dataset":raw.name,"counts":{s:sum(c.split==s for c in cases) for s in ("train","validation","test")},
            "scope":"local dataset export, not model training or external accuracy qualification"})
        if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
        os.rename(stage,dest)
    return dest
