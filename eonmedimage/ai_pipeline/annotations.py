"""Reviewed thin-structure annotations and coverage checks.

Unlabelled structures must not silently become supervised background.
The operator explicitly declares exhaustive labels on the selected grid.
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from .contracts import fingerprint
from .dataset import load_manifest
from ..exchange.bundle import digest
from ..io.volume import read_volume

def assemble_annotations(image,masks,class_ids,*,reviewed,fully_annotated,required):
    if image.kind!="intensity" or reviewed is not True or fully_annotated is not True:
        raise ValueError("explicit exhaustive annotation and operator review required")
    if not isinstance(masks,dict) or not isinstance(class_ids,dict) or not class_ids or set(masks)!=set(class_ids):
        raise ValueError("one explicitly supplied mask per declared foreground class")
    ids=list(class_ids.values())
    if any(not isinstance(k,str) or not k for k in class_ids) or any(type(i)is not int for i in ids) or sorted(ids)!=list(range(1,len(ids)+1)):
        raise ValueError("unique contiguous foreground class IDs required")
    required=set(required)
    if not required<=set(class_ids): raise ValueError("unknown required annotation")
    out=np.zeros(image.shape,np.uint32); report={}
    for name,k in class_ids.items():
        v=masks[name]
        if v.kind!="mask" or v.shape!=image.shape or not v.spatial.same(image.spatial): raise ValueError("annotation grid mismatch")
        m=v.data.astype(bool)
        if np.any((out!=0)&m) or (name in required and not m.any()):
            raise ValueError("overlapping or missing required annotation")
        out[m]=k
        report[name]={"class_id":k,"voxels":int(m.sum()),"volume_mm3":float(m.sum()*np.prod(image.spatial.spacing)),
                      "components":int(ndi.label(m,ndi.generate_binary_structure(3,1))[1]),"mask_sha256":fingerprint(v)}
    labels=image.with_data(out,"label")
    return labels,{"schema":"eonmedimage.ai.annotation.v1","reviewed":True,"fully_annotated":True,
                  "input_sha256":fingerprint(image),"labels_sha256":fingerprint(labels),"classes":report,
                  "scope":"operator declaration; not independently authenticated annotation truth"}

def audit_annotation_coverage(manifest,annotation_spec,*,thin_ids,min_groups_per_split=1):
    """Check reviewed exhaustive-label declarations bound to every case file."""
    if not thin_ids or len(set(thin_ids))!=len(thin_ids) or any(type(k)is not int or k<=0 for k in thin_ids) or type(min_groups_per_split)is not int or min_groups_per_split<1:
        raise ValueError("explicit thin classes and coverage threshold required")
    cases=load_manifest(manifest,verify=False)
    doc=json.loads(Path(annotation_spec).read_text())
    if set(doc)!={"schema","cases"} or doc["schema"]!="eonmedimage.ai.annotation-coverage.v1" or set(doc["cases"])!={c.id for c in cases}:
        raise ValueError("annotation declarations must cover exact case set")
    coverage={s:{k:set() for k in thin_ids} for s in ("train","validation","test")}
    for c in cases:
        row=doc["cases"][c.id]
        if set(row)!={"reviewed","fully_annotated","image_sha256","reference_sha256","annotated_ids"} or row["reviewed"] is not True or row["fully_annotated"] is not True or row["image_sha256"]!=c.image_sha256 or row["reference_sha256"]!=c.reference_sha256:
            raise ValueError("annotation review/hash mismatch")
        declared=row["annotated_ids"]
        if not isinstance(declared,list) or len(set(declared))!=len(declared) or any(type(k)is not int or k<=0 for k in declared) or not set(thin_ids)<=set(declared):
            raise ValueError("missing exhaustive thin-class declaration")
        _,ref=c.load()
        observed=set(map(int,np.unique(ref.data)))-{0}
        if not observed<=set(declared): raise ValueError("undeclared annotated class")
        for k in thin_ids:
            if k in observed: coverage[c.split][k].add(c.group)
    counts={s:{str(k):len(g) for k,g in v.items()} for s,v in coverage.items()}
    passed=all(n>=min_groups_per_split for v in counts.values() for n in v.values())
    return {"passed":passed,"patient_group_counts":counts,"dataset_sha256":digest(manifest),
            "annotation_spec_sha256":digest(annotation_spec),"scope":"exhaustive operator declarations and observed coverage, not clinical ground truth"}
