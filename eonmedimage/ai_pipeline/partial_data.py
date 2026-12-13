"""Development-only partial labels, including explicitly supervised negatives.

The v1 Case.load contract intentionally remains unchanged. Empty reference
volumes are permitted here only with explicit exhaustive negative classes.
"""
import json
import math
from pathlib import Path

import numpy as np

from ..exchange.bundle import digest
from ..io.volume import read_volume
from .contracts import aligned, numeric_image_fingerprint
from .dataset import load_manifest
from .dissection_research import CLASSES, STATES

LABELS=dict(zip(CLASSES,range(1,7)))


def load_case(case):
    for p,expected in ((case.image,case.image_sha256),(case.reference,case.reference_sha256)):
        if p.is_symlink() or not p.is_file() or digest(p)!=expected:
            raise ValueError("case asset identity differs")
    image=read_volume(case.image)
    ref=aligned(image,read_volume(case.reference,"label"))
    return image,ref


def development(manifest,declaration,max_case_voxels):
    cases=load_manifest(manifest,verify=False)
    if {c.split for c in cases}!={"train","validation"}:
        raise ValueError("development-only train/validation manifest required")
    doc=json.loads(Path(declaration).read_text(encoding="utf-8"))
    if (set(doc)!={"schema","class_ids","cases"} or
            doc["schema"]!="eonmedimage.ai.partial-development.v1" or doc["class_ids"]!=LABELS
            or set(doc["cases"])!={c.id for c in cases}):
        raise ValueError("explicit exact partial development declaration required")
    flags,seen={},set()
    coverage={s:{k:set() for k in CLASSES} for s in ("train","validation")}
    for c in cases:
        row=doc["cases"][c.id]
        if (set(row)!={"reviewed","image_sha256","reference_sha256","states"}
                or row["reviewed"] is not True or row["image_sha256"]!=c.image_sha256
                or row["reference_sha256"]!=c.reference_sha256 or set(row["states"])!=set(CLASSES)):
            raise ValueError("annotation declaration identity differs")
        image,ref=load_case(c)
        if math.prod(image.shape)>max_case_voxels:
            raise ValueError("case exceeds voxel budget")
        key=numeric_image_fingerprint(image)
        if key in seen:
            raise ValueError("duplicate numeric image")
        seen.add(key)
        labels=set(map(int,np.unique(ref.data)))
        if not labels<=set(range(7)):
            raise ValueError("unknown reference class")
        exhaustive=[True]
        for k,i in LABELS.items():
            state=row["states"][k]
            if state not in STATES or (i in labels)!=(state in ("present","partial")):
                raise ValueError("class declaration conflicts with label voxels")
            exhaustive.append(state in ("present","absent"))
            if i in labels:
                coverage[c.split][k].add(c.group)
        if not ref.data.any() and not any(exhaustive[1:]):
            raise ValueError("all-zero crop has no explicit negative supervision")
        flags[c.id]=exhaustive
    return cases,flags,{s:{k:len(v) for k,v in row.items()} for s,row in coverage.items()}
