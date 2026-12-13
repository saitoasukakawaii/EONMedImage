"""Shared-node tetrahedral research geometry from reviewed dissection labels.

Six Freudenthal simplices per occupied voxel, one global corner lattice.
Explicit exterior patch rules; no inferred physiological boundary condition.
"""
from dataclasses import dataclass
from itertools import permutations, product
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from .interfaces import dissection_labels

_CORNERS=np.array(list(product((0,1),repeat=3)),dtype=np.int64)
_PERMS=list(permutations(range(3)))
_TETS=[]
for perm in _PERMS:
    p=np.vstack((np.zeros(3,int),np.cumsum(np.eye(3,dtype=int)[list(perm)],axis=0)))
    _TETS.append(p@[4,2,1])
_TETS=np.array(_TETS)
_FACES=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])


@dataclass(frozen=True,eq=False)
class LabelledTet:
    points: np.ndarray
    cells: np.ndarray
    labels: np.ndarray
    lattice: np.ndarray
    exterior_faces: np.ndarray
    exterior_labels: np.ndarray

    def anatomy(self):
        return np.where(self.labels>=100,5,self.labels)

    def metrics(self,points=None):
        p=self.points if points is None else points
        a,b,c,d=p[self.cells].transpose(1,0,2)
        u,v,w=b-a,c-a,d-a
        det=np.einsum('ij,ij->i',u,np.cross(v,w))
        edge=sum(np.einsum('ij,ij->i',q,q) for q in (u,v,w,c-b,d-c,d-b))
        ratio=12*np.cbrt(np.maximum(det,0)/2)**2/edge
        return det/6,ratio

    def contacts(self):
        """Group simplex faces by exact identity; return internal label transitions."""
        raw=self.cells[:,_FACES].reshape(-1,3)
        key=np.sort(raw,axis=1)
        order=np.lexsort(key.T[::-1])
        paired=np.all(key[order[:-1]]==key[order[1:]],axis=1)
        if np.any(paired[1:]&paired[:-1]): raise ValueError('non-manifold tetrahedral face')
        a,b=order[:-1][paired],order[1:][paired]
        labels=self.labels
        different=labels[a//4]!=labels[b//4]
        return raw[a[different]],labels[a[different]//4],labels[b[different]//4]


def tetrahedralize(anatomy,*,max_voxels=100_000):
    if anatomy.report()['fluid_components']!=1: raise ValueError('isolated fluid components require explicit physics; cannot create a connected FSI case')
    volume,names,fluid,solid=dissection_labels(anatomy)
    if 5 in names: raise ValueError('thrombus requires an explicit additional material model')
    if not anatomy.tears or 4 not in names: raise ValueError('wall and at least one tear required for connected FSI reference')
    vox=np.argwhere(volume.data>0)
    if len(vox)>max_voxels: raise ValueError('occupied voxel budget exceeded; crop reviewed ROI')
    lattice,inv=np.unique((vox[:,None,:]+_CORNERS).reshape(-1,3),axis=0,return_inverse=True)
    cells=inv.reshape(-1,8)[:,_TETS].reshape(-1,4)
    points=volume.spatial.world(lattice-.5)
    a,b,c,d=points[cells].transpose(1,0,2)
    det=np.einsum('ij,ij->i',b-a,np.cross(c-a,d-a))
    cells[det<0]=cells[det<0][:,[1,0,2,3]]
    labels=np.repeat(volume.data[tuple(vox.T)],6)
    raw=cells[:,_FACES].reshape(-1,3)
    key=np.sort(raw,axis=1); order=np.lexsort(key.T[::-1])
    paired=np.all(key[order[:-1]]==key[order[1:]],axis=1)
    if np.any(paired[1:]&paired[:-1]): raise ValueError('non-manifold tetrahedral face')
    exterior=order[~(np.r_[False,paired]|np.r_[paired,False])]
    out=LabelledTet(points,cells,labels,lattice,raw[exterior],labels[exterior//4])
    v,q=out.metrics()
    if not np.isfinite(v).all() or np.any(v<=0) or not np.isfinite(q).all():
        raise ValueError('invalid initial tetrahedra')
    return out


def smooth_interfaces(mesh,*,iterations=3,relaxation=.25,max_displacement_mm=.15,
                      max_label_volume_change=.02,min_mean_ratio=.05):
    """Move only interior vertices on exactly one material-pair interface.

    Simultaneous Laplacian update with backtracking. All exterior and
    multi-material junction nodes are fixed. The shared Tet4 connectivity,
    anatomical labels, and exterior face identity never change.
    """
    if type(iterations)!=int or not 0<=iterations<=100 or not all(np.isfinite(x) for x in (relaxation,max_displacement_mm,max_label_volume_change,min_mean_ratio)) or not 0<relaxation<=1 or max_displacement_mm<=0 or not 0<=max_label_volume_change<1 or not 0<min_mean_ratio<=1:
        raise ValueError('invalid smoothing controls')
    faces,left,right=mesh.contacts()
    n=len(mesh.points)
    pairs=np.sort(np.column_stack((left,right)),axis=1)
    _,pair_id=np.unique(pairs,axis=0,return_inverse=True)
    incidents=np.unique(np.column_stack((faces.ravel(),np.repeat(pair_id.ravel(),3))),axis=0)
    pair_counts=np.bincount(incidents[:,0],minlength=n)
    free=pair_counts==1
    free[np.unique(mesh.exterior_faces)]=False
    # A node that touches a third material even without a complete interface
    # face is a junction and must not move.
    node_labels=np.unique(np.column_stack((mesh.cells.ravel(),np.repeat(mesh.labels,4))),axis=0)
    free &= np.bincount(node_labels[:,0],minlength=n)==2
    edges=np.unique(np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    i,j=edges.T
    graph=coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr()
    degree=np.asarray(graph.sum(axis=1)).ravel()
    base=mesh.points; p=base.copy()
    v0,q0=mesh.metrics()
    if np.min(q0)<min_mean_ratio: raise ValueError('initial tetrahedron below minimum mean ratio')
    ids,idx=np.unique(mesh.labels,return_inverse=True); idx=idx.ravel()
    original=np.bincount(idx,weights=v0)
    accepted=[]; rejected=0
    for _ in range(iterations):
        if not free.any(): break
        delta=np.zeros_like(p)
        delta[free]=(graph@p)[free]/degree[free,None]-p[free]
        if np.max(np.linalg.norm(delta[free],axis=1))<1e-12: break
        step=relaxation
        for _ in range(16):
            trial=p+step*delta
            disp=np.linalg.norm(trial-base,axis=1)
            if disp.max()<=max_displacement_mm:
                v,q=mesh.metrics(trial)
                change=np.bincount(idx,weights=v)/original-1
                if np.isfinite(v).all() and np.isfinite(q).all() and np.all(v>0) and q.min()>=min_mean_ratio and np.max(np.abs(change))<=max_label_volume_change+1e-12:
                    p=trial; accepted.append(float(step)); break
            step*=.5; rejected+=1
        else: break
    v,q=mesh.metrics(p)
    result=LabelledTet(p,mesh.cells,mesh.labels,mesh.lattice,mesh.exterior_faces,mesh.exterior_labels)
    report={'accepted_steps':accepted,'rejected_trials':rejected,'movable_nodes':int(free.sum()),
            'moved_nodes':int(np.count_nonzero(np.linalg.norm(p-base,axis=1)>1e-12)),
            'max_displacement_mm':float(np.linalg.norm(p-base,axis=1).max()),
            'min_mean_ratio_before':float(q0.min()),'min_mean_ratio_after':float(q.min()),
            'label_volume_mm3_before':{str(k):float(x) for k,x in zip(ids,original)},
            'label_volume_mm3_after':{str(k):float(x) for k,x in zip(ids,np.bincount(idx,weights=v))},
            'qualification':'local_tet_orientation_and_volume_only_not_global_collision_proof'}
    return result,report


def boundary_tags(mesh,rules):
    """Explicit exterior rules: original voxel corner-lattice axis/index + anatomy labels.

    Rule label IDs are 1,2,3,4 or 100+ individual tears. Fluid exterior must
    be assigned exactly once; unassigned solid exterior is tag 14.
    """
    if not isinstance(rules,list) or not rules: raise ValueError('explicit boundary rules required')
    f=mesh.exterior_faces; labels=mesh.exterior_labels; coords=mesh.lattice[f]
    fluid=np.isin(labels,[1,2])|(labels>=100)
    tags=np.where(fluid,0,14).astype(np.int64)
    matched=np.zeros(len(f),bool)
    for r in rules:
        if set(r)!={'axis','corner_index','labels','tag'}: raise ValueError('invalid boundary rule keys')
        axis,index,which,tag=(r[k] for k in ('axis','corner_index','labels','tag'))
        if type(axis)!=int or not 0<=axis<3 or type(index)!=int or type(tag)!=int or not isinstance(which,list) or not which or any(type(x)!=int for x in which):
            raise ValueError('invalid boundary rule')
        mask=(coords[:,:,axis]==index).all(axis=1)&np.isin(labels,which)
        if not mask.any() or np.any(mask&matched): raise ValueError('empty or overlapping boundary rule')
        if np.any(mask&fluid) and not (tag in (1,2) or 100<=tag<=2147483647):
            raise ValueError('fluid exterior requires inlet/outlet tag')
        if np.any(mask&~fluid) and tag not in (11,12,14): raise ValueError('solid exterior tag invalid')
        tags[mask]=tag; matched|=mask
    if np.any(tags==0) or 1 not in tags or not any(t==2 or t>=100 for t in tags[fluid]) or set(tags[~fluid])!={11,12,14}:
        raise ValueError('incomplete fluid ports or solid ends; do not infer missing labels')
    return tags


def export_tet_reference(mesh,rules,path):
    tags=boundary_tags(mesh,rules)
    with Path(path).open('xb') as f:
        np.savez_compressed(f,format=np.array(1),points=mesh.points,cells=mesh.cells,
                            anatomy=mesh.anatomy(),exterior_faces=mesh.exterior_faces,exterior_tags=tags)
