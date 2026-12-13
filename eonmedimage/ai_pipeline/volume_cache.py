"""Verified local NPY mmap cache for bounded patch reads.

Initial decoding requires source-sized memory; after publication, patch
reads need only patch-sized arrays. No remote files or patient data upload.
"""
import json,os,tempfile
from pathlib import Path
import numpy as np
from ..core.image import Spatial,ImageVolume
from ..exchange.bundle import digest,dump_json
from .contracts import numeric_image_fingerprint
from .dataset import load_manifest
from ..io.volume import read_volume

def build_cache(manifest,destination,*,max_bytes):
    if type(max_bytes)is not int or max_bytes<1: raise ValueError("explicit positive disk budget required")
    cases=load_manifest(manifest,verify=False)
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    consumed=0; rows={}; seen=set()
    with tempfile.TemporaryDirectory(prefix=".eon-cache-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"cache"; stage.mkdir()
        for c in cases:
            image,ref=c.load()
            key=numeric_image_fingerprint(image)
            if key in seen: raise ValueError("duplicate image content in cache")
            seen.add(key)
            folder=stage/c.id; folder.mkdir()
            n=image.data.nbytes+ref.data.nbytes
            # Include NPY headers and per-case metadata in conservative allowance.
            if consumed+n+8192>max_bytes: raise ValueError("cache exceeds configured disk budget")
            np.save(folder/"image.npy",np.ascontiguousarray(image.data),allow_pickle=False)
            np.save(folder/"label.npy",np.ascontiguousarray(ref.data),allow_pickle=False)
            rows[c.id]={"split":c.split,"group":c.group,"image_sha256":c.image_sha256,
                "reference_sha256":c.reference_sha256,"shape":list(image.shape),"spatial":image.spatial.to_dict(),
                "image_dtype":image.data.dtype.str,"label_dtype":ref.data.dtype.str,"numeric_sha256":key,
                "image_cache_sha256":digest(folder/"image.npy"),"label_cache_sha256":digest(folder/"label.npy")}
            consumed+=sum(p.stat().st_size for p in folder.iterdir())
            del image,ref
        dump_json(stage/"manifest.json",{"schema":"eonmedimage.ai.mmap-cache.v1","dataset_sha256":digest(manifest),
            "cases":rows,"bytes":consumed,"scope":"local decoded array cache; verify before each process opens it"})
        if sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())>max_bytes: raise ValueError("cache exceeds disk budget")
        if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
        os.rename(stage,dest)
    return dest

class CachedCase:
    def __init__(self,root,manifest,case_id):
        root=Path(root)
        if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")): raise ValueError("unsafe cache")
        doc=json.loads((root/"manifest.json").read_text())
        if doc.get("schema")!="eonmedimage.ai.mmap-cache.v1" or doc["dataset_sha256"]!=digest(manifest):
            raise ValueError("cache dataset mismatch")
        cases={c.id:c for c in load_manifest(manifest,verify=False)}
        c=cases[case_id]; row=doc["cases"][case_id]; folder=root/c.id
        for name,expected in ((c.image,c.image_sha256),(c.reference,c.reference_sha256)):
            if digest(name)!=expected: raise ValueError("source asset changed")
        if row["image_sha256"]!=c.image_sha256 or row["reference_sha256"]!=c.reference_sha256 or row["split"]!=c.split or row["group"]!=c.group:
            raise ValueError("case identity mismatch")
        for file,key in (("image.npy","image_cache_sha256"),("label.npy","label_cache_sha256")):
            if digest(folder/file)!=row[key]: raise ValueError("cache byte mismatch")
        self.spatial=Spatial.from_dict(row["spatial"])
        self.numeric_sha256=row["numeric_sha256"]
        self.image=np.load(folder/"image.npy",mmap_mode="r",allow_pickle=False)
        self.label=np.load(folder/"label.npy",mmap_mode="r",allow_pickle=False)
        if not self.image.flags.c_contiguous or not self.label.flags.c_contiguous or list(self.image.shape)!=row["shape"] or self.label.shape!=self.image.shape or self.image.dtype.str!=row["image_dtype"] or self.label.dtype.str!=row["label_dtype"]:
            raise ValueError("cache shape/dtype mismatch")
    def patch(self,start,size):
        if len(start)!=3 or len(size)!=3 or any(type(i)is not int for i in (*start,*size)) or any(a<0 or n<1 or a+n>s for a,n,s in zip(start,size,self.image.shape)):
            raise ValueError("invalid patch bounds")
        sl=tuple(slice(a,a+n) for a,n in zip(start,size))
        spatial=Spatial(self.spatial.world(start),self.spatial.spacing,self.spatial.direction)
        return ImageVolume(self.image[sl],spatial),ImageVolume(self.label[sl],spatial,"label")


    def sampling_index(self,block=1_000_000,*,by_class=False,max_index_bytes=64_000_000):
        from .patch_sampling import ForegroundIndex
        return ForegroundIndex.build(self.label,block=block,by_class=by_class,max_index_bytes=max_index_bytes)

    def label_inventory(self,block=1_000_000):
        """Compatibility view for callers inspecting the foreground inventory."""
        index=self.sampling_index(block)
        return set(index.ids),index.foreground.copy()

    def patches(self,policy,rng,*,validation,inventory=None,block=1_000_000):
        from .patch_sampling import ForegroundIndex,iter_patches
        if inventory is not None and not isinstance(inventory,ForegroundIndex):
            # Legacy two-item inventories do not bind their original block
            # size. Rebuild instead of trusting incompatible offsets.
            inventory=None
        if inventory is None and not validation and policy["foreground_fraction"]>0:
            inventory=self.sampling_index(block,by_class=policy.get("foreground_sampling","voxel")=="class")
        yield from iter_patches(self.image,self.label,self.spatial.spacing,policy,rng,
                                validation=validation,index=inventory)
