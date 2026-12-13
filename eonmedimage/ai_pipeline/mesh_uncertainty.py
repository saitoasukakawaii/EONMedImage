"""Uncertainty-driven Tet4 marking, not a PDE error estimator.

EONMesh revision 93be3633d1f89900eddfdd87f2079b5a32ad1259 supplies the
verified nested refinement interface. It rejects anatomy-labelled/hybrid
meshes; do not silently drop those labels.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from pathlib import Path
from ..exchange.bundle import digest
from .contracts import fingerprint

def mark_cells(points_m,cells,uncertainty,*,threshold,max_cells):
    """Sample vertex and centroid uncertainty on a physical LPS grid."""
    p=np.asarray(points_m,float); t=np.asarray(cells)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or t.ndim!=2 or t.shape[1]!=4 or t.dtype.kind not in "iu" or not len(t) or t.min()<0 or t.max()>=len(p):
        raise ValueError("finite SI Tet4 mesh required")
    if uncertainty.kind!="intensity" or np.any((uncertainty.data<0)|(uncertainty.data>1)):
        raise ValueError("explicit uncertainty field in [0,1] required")
    if not np.isfinite(threshold) or not 0<threshold<=1 or type(max_cells)is not int or max_cells<1:
        raise ValueError("positive threshold and mark budget required")
    field=uncertainty.data.astype(np.float32,copy=False)
    score=np.empty(len(t),float)
    for start in range(0,len(t),32768):
        end=min(start+32768,len(t))
        xyz=p[t[start:end]]*1000.
        sample=np.concatenate((xyz,xyz.mean(axis=1,keepdims=True)),axis=1)
        ij=uncertainty.spatial.index(sample.reshape(-1,3))
        if (ij< -1e-7).any() or (ij>np.asarray(uncertainty.shape)-1+1e-7).any():
            raise ValueError("mesh samples outside uncertainty field; explicit coverage required")
        ij=np.clip(ij,0,np.asarray(uncertainty.shape)-1)
        vals=map_coordinates(field,ij.T,order=1,mode="nearest")
        score[start:end]=vals.reshape(-1,5).max(1)
    eligible=np.flatnonzero(score>=threshold)
    order=np.lexsort((eligible,-score[eligible]))
    return (eligible[order[:max_cells]]+1).tolist(),score

def refine_from_uncertainty(mesh,uncertainty,destination,*,threshold,max_cells,settings,reviewed):
    if reviewed is not True: raise ValueError("explicit research mesh refinement approval required")
    from eonmesh.transform import _input,transform,verify
    source=Path(mesh)
    identity=digest(source/"manifest.json")
    p,t,_,_,_,_=_input(source)
    ids,scores=mark_cells(p,t,uncertainty,threshold=threshold,max_cells=max_cells)
    if not ids: raise ValueError("no uncertainty marks above threshold")
    marked={"source_manifest_sha256":identity,"marked_cell_ids":ids}
    receipt=transform(source,destination,"refine",settings,marked)
    verify(source,destination)
    return {"uncertainty_sha256":fingerprint(uncertainty),"source_manifest_sha256":identity,
            "threshold":threshold,"marked_cell_ids":ids,"mark_scores":[float(scores[i-1]) for i in ids],
            "transform":receipt,"scope":"uncertainty-driven protected Tet4 refinement, not a numerical error bound"}
