"""Immutable development-only mmap cache, including explicit negative crops."""
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from ..core.image import Spatial
from ..exchange.bundle import digest,dump_json
from .dataset import load_manifest
from .partial_data import development,load_case
from .patch_sampling import ForegroundIndex,iter_patches

SCHEMA="eonmedimage.ai.partial-mmap.v1"


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def build(manifest,declaration,destination,*,max_bytes,max_case_voxels):
    if any(type(v) is not int or v<1 for v in (max_bytes,max_case_voxels)):
        raise ValueError("explicit positive cache budgets required")
    hashes={"dataset":digest(manifest),"declaration":digest(declaration)}
    cases,flags,coverage=development(manifest,declaration,max_case_voxels)
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    consumed=0; rows={}
    with tempfile.TemporaryDirectory(prefix=".partial-mmap-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"cache"; stage.mkdir()
        for c in cases:
            image,ref=load_case(c)
            if consumed+image.data.nbytes+ref.data.nbytes+8192>max_bytes:
                raise ValueError("cache exceeds disk budget")
            folder=stage/c.id; folder.mkdir()
            for name,data in (("image.npy",image.data),("label.npy",ref.data)):
                np.save(folder/name,np.ascontiguousarray(data),allow_pickle=False)
            files={name:digest(folder/name) for name in ("image.npy","label.npy")}
            rows[c.id]={"group":c.group,"split":c.split,"image_sha256":c.image_sha256,
                        "reference_sha256":c.reference_sha256,"shape":list(image.shape),
                        "spatial":image.spatial.to_dict(),"image_dtype":image.data.dtype.str,
                        "label_dtype":ref.data.dtype.str,"foreground":bool(ref.data.any()),
                        "files":files}
            consumed+=sum(p.stat().st_size for p in folder.iterdir())
        if hashes!={"dataset":digest(manifest),"declaration":digest(declaration)}:
            raise ValueError("source manifest or declaration changed")
        doc={"schema":SCHEMA,"input_sha256":hashes,"cases":rows,"flags":flags,
             "positive_group_coverage":coverage,"bytes":consumed,
             "scope":"local approved development cache; not new annotation truth"}
        dump_json(stage/"manifest.json",doc)
        if sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())>max_bytes:
            raise ValueError("cache exceeds disk budget")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        os.rename(stage,dest)
    return {"cache_sha256":digest(dest/"manifest.json"),"cases":len(rows),"bytes":consumed}


def check(root,sha,manifest,declaration,*,max_case_voxels):
    root=Path(root)
    if root.is_symlink() or not root.is_dir() or digest(root/"manifest.json")!=sha or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("cache identity differs or unsafe path")
    doc=_read(root/"manifest.json")
    if doc["schema"]!=SCHEMA or doc["input_sha256"]!={"dataset":digest(manifest),"declaration":digest(declaration)}:
        raise ValueError("cache source contract differs")
    cases=load_manifest(manifest,verify=False)
    if {c.split for c in cases}!={"train","validation"} or set(doc["cases"])!={c.id for c in cases} or set(doc["flags"])!=set(doc["cases"]):
        raise ValueError("cache must contain the exact development cases")
    expected={"manifest.json"}
    total=0
    for c in cases:
        row=doc["cases"][c.id]
        if (row["group"]!=c.group or row["split"]!=c.split
                or row["image_sha256"]!=c.image_sha256 or row["reference_sha256"]!=c.reference_sha256
                or digest(c.image)!=c.image_sha256 or digest(c.reference)!=c.reference_sha256
                or math.prod(row["shape"])>max_case_voxels or set(row["files"])!={"image.npy","label.npy"}):
            raise ValueError("cache case source or budget differs")
        for name,h in row["files"].items():
            p=root/c.id/name
            expected.add(p.relative_to(root).as_posix())
            if digest(p)!=h:
                raise ValueError("cache array identity differs")
            total+=p.stat().st_size
        Cached(root,c.id,row)
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual!=expected or total!=doc["bytes"]:
        raise ValueError("cache asset set differs")
    return doc,cases


class Cached:
    """Read-only arrays; no whole-case decode during epoch sampling."""
    def __init__(self,root,case,row):
        folder=Path(root)/case
        self.spatial=Spatial.from_dict(row["spatial"])
        self.image=np.load(folder/"image.npy",mmap_mode="r",allow_pickle=False)
        self.label=np.load(folder/"label.npy",mmap_mode="r",allow_pickle=False)
        if (list(self.image.shape)!=row["shape"] or self.image.shape!=self.label.shape
                or self.image.dtype.str!=row["image_dtype"] or self.label.dtype.str!=row["label_dtype"]
                or not self.image.flags.c_contiguous or not self.label.flags.c_contiguous):
            raise ValueError("cache array metadata differs")
        self.foreground=row["foreground"]
        self.index=None

    def patches(self,policy,rng,*,validation):
        if not self.foreground:
            policy={**policy,"foreground_fraction":0.}
        if not validation and policy["foreground_fraction"] and self.index is None:
            self.index=ForegroundIndex.build(self.label,by_class=True)
        yield from iter_patches(self.image,self.label,self.spatial.spacing,policy,rng,
                                validation=validation,index=self.index)
