"""Resumable public development-only subset import; never imports final test 33–40."""
import json,os,shutil
from pathlib import Path
from ..exchange.bundle import digest,dump_json
from .graz import REV,validate_splits,import_graz
from .dataset import load_manifest
from .contracts import numeric_image_fingerprint

def _size(root):
    total=0
    for p in root.rglob("*"):
        if p.is_symlink(): raise ValueError("unsafe subset asset")
        if p.is_file(): total+=p.stat().st_size
        elif not p.is_dir(): raise ValueError("nonregular subset asset")
    return total

def import_development_subset(splits,destination,*,overlap_policy,max_disk_bytes,
                              max_image_bytes=800_000_000,max_mask_bytes=20_000_000,
                              max_voxels=300_000_000,reuse=False,_import=import_graz):
    """Atomic case-level reuse and a complete-manifest gate.

    This is an exploratory subset of the fixed study's development patients.
    It is not the final independent 40-case study. The public source revision
    and per-case downloaded bytes are checked before publishing the manifest.
    """
    selected=validate_splits(splits)
    if not all(splits[k] for k in ("train","validation","test")) or any(i>32 for _,i in selected):
        raise ValueError("nonempty development-only splits; final cases 33–40 excluded")
    if overlap_policy not in ("reject","true_lumen_wins") or any(type(x)is not int or x<1 for x in (max_disk_bytes,max_image_bytes,max_mask_bytes,max_voxels)):
        raise ValueError("positive byte/voxel budgets and explicit overlap policy required")
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.graz.development-subset.v1","revision":REV,
              "splits":{k:sorted(v) for k,v in splits.items()},"overlap_policy":overlap_policy,
              "max_disk_bytes":max_disk_bytes,"max_image_bytes":max_image_bytes,
              "max_mask_bytes":max_mask_bytes,"max_voxels":max_voxels}
    if root.is_symlink(): raise ValueError("unsafe subset directory")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("existing or changed subset contract")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    lock=root/"IMPORT.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        rows=[]; seen=set(); receipts=[]
        # Never leave a complete published manifest after a failed recheck.
        complete=root/"dataset.json"
        if complete.is_symlink(): raise ValueError("unsafe subset manifest")
        # The combined manifest is tiny. Remove it before re-verification
        # so an interrupted validation cannot advertise a complete cohort.
        complete.unlink(missing_ok=True)
        summary_path=root/"summary.json"
        if summary_path.is_symlink(): raise ValueError("unsafe subset summary")
        summary_path.unlink(missing_ok=True)
        for split,i in sorted(selected,key=lambda r:r[1]):
            folder=root/f"Case_{i:02d}"
            reused=folder.exists()
            if _size(root)>max_disk_bytes: raise ValueError("subset disk budget exceeded")
            if not reused:
                # Source byte cap plus one decoded merged reference and small
                # metadata allowance. Conservative preflight, not a disk
                # reservation; other processes may consume free space.
                reserve=max_image_bytes+2*max_mask_bytes+4*max_voxels+1_000_000
                if shutil.disk_usage(root).free<reserve:
                    raise ValueError("insufficient free disk for one bounded CTA import")
                one={k:([i] if k==split else []) for k in splits}
                _import(one,folder,overlap_policy=overlap_policy,max_image_bytes=max_image_bytes,
                        max_mask_bytes=max_mask_bytes,max_voxels=max_voxels)
            if folder.is_symlink() or any(p.is_symlink() for p in folder.rglob("*")): raise ValueError("unsafe case assets")
            doc=json.loads((folder/"source.json").read_text())
            key=f"Graz_{i:02d}"
            if doc.get("schema")!="eonmedimage.ai.graz.v1" or doc.get("source_revision")!=REV or len(doc["cases"])!=1:
                raise ValueError("pinned public source receipt differs")
            origin=doc["cases"][0]
            names={f"cta{i:02d}s.nrrd",f"truelumen{i:02d}.seg.nrrd",f"falselumen{i:02d}.seg.nrrd"}
            if origin["case"]!=key or origin["overlap_policy"]!=overlap_policy or set(origin["source_files"])!=names:
                raise ValueError("public source file set differs")
            for name,sha in origin["source_files"].items():
                path=folder/key/name
                if not path.is_file() or digest(path)!=sha: raise ValueError("public source asset changed")
            cases=load_manifest(folder/"dataset.json",verify=False)
            if len(cases)!=1: raise ValueError("one case per source receipt required")
            c=cases[0]
            if (c.id,c.group,c.split)!=(key,key,split) or c.image!=folder/key/f"cta{i:02d}s.nrrd" or c.reference!=folder/key/"reference.nrrd" or c.image_sha256!=origin["source_files"][c.image.name]:
                raise ValueError("public case identity differs")
            im,ref=c.load()
            if im.data.size>max_voxels: raise ValueError("decoded case exceeds voxel budget")
            content=numeric_image_fingerprint(im)
            if content in seen: raise ValueError("duplicate subset image content")
            seen.add(content)
            del im,ref
            rows.append({"id":c.id,"group":c.group,"split":split,"image":c.image.relative_to(root).as_posix(),
                         "reference":c.reference.relative_to(root).as_posix(),"image_sha256":c.image_sha256,"reference_sha256":c.reference_sha256})
            receipts.append({"case":i,"split":split,"source_sha256":digest(folder/"source.json"),"reused":reused})
            if _size(root)>max_disk_bytes: raise ValueError("subset disk budget exceeded after case import")
            print("GRAZ_DEVELOPMENT_CASE",len(rows),"/",len(selected),"REUSED" if reused else "IMPORTED",flush=True)
        tmp=root/".dataset.tmp"
        if tmp.is_symlink(): raise ValueError("unsafe subset temporary manifest")
        dump_json(tmp,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
        load_manifest(tmp,verify=False)
        if _size(root)>max_disk_bytes: raise ValueError("subset disk budget exceeded")
        os.replace(tmp,complete)
        summary={"state":"DATA_READY","revision":REV,"dataset_sha256":digest(complete),
                 "contract_sha256":digest(root/"contract.json"),"complete_cases":len(rows),
                 "cases":receipts,"scope":"exploratory development-only cohort; no final test access"}
        dump_json(summary_path,summary)
        return complete
    except Exception as exc:
        # A partial directory can be resumed, but must not advertise a
        # complete cohort or preserve a stale scientific-success receipt.
        (root/"dataset.json").unlink(missing_ok=True)
        if not (root/"summary.json").is_symlink():
            dump_json(root/"summary.json",{"state":"INCOMPLETE","revision":REV,
                "complete_cases":len(rows),"cases":receipts,"error_type":type(exc).__name__})
        raise
    finally: lock.unlink(missing_ok=True)
