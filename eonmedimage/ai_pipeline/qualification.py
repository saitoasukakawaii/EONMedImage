"""Independent review-chain reconstruction and geometry-safe label export."""
import json
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest
from ..io.volume import read_volume,write_volume
from .contracts import aligned,fingerprint
from .evidence import check_evidence

def export_labels(directory,reference_path,destination):
    root=Path(directory); check_evidence(root)
    src=read_volume(reference_path)
    original=read_volume(root/"input.npz")
    if fingerprint(src)!=fingerprint(original):
        raise ValueError("selected source does not match the evidence input")
    pred=aligned(src,read_volume(root/"prediction.npz","label"))
    dest=Path(destination)
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    write_volume(pred,dest)
    return json.loads((root/"run.json").read_text())["model"]["labels"]

def check_review_chain(original,reviewed):
    """Independently reconstruct transition counts against the actual parent."""
    a,b=Path(original),Path(reviewed)
    ar,br=check_evidence(a),check_evidence(b)
    run=json.loads((b/"run.json").read_text()); previous=json.loads((a/"run.json").read_text())
    if run.get("parent_evidence_sha256")!=digest(a/"manifest.json") or run["model"]!=previous["model"] or ar["input_sha256"]!=br["input_sha256"] or ar["ground_truth_sha256"]!=br["ground_truth_sha256"] or ar["policy"]!=br["policy"]:
        raise ValueError("review chain mismatch")
    for k in ("configuration.json",):
        if (a/k).exists()!=(b/k).exists() or ((a/k).exists() and digest(a/k)!=digest(b/k)):
            raise ValueError("review configuration mismatch")
    x=read_volume(a/"prediction.npz","label"); y=aligned(x,read_volume(b/"prediction.npz","label"))
    changed=x.data!=y.data; transitions=[]
    if changed.any():
        pairs,counts=np.unique(np.column_stack((x.data[changed],y.data[changed])),axis=0,return_counts=True)
        transitions=[{"from":int(i),"to":int(j),"voxels":int(n)} for (i,j),n in zip(pairs,counts)]
    actual={"before":fingerprint(x),"after":fingerprint(y),"changed_voxels":int(changed.sum()),"transitions":transitions}
    if actual!=json.loads((b/"edit.json").read_text()) or not (b/"review.json").is_file():
        raise ValueError("edit reconstruction mismatch")
    return actual
