"""Automatically enumerate TL/FL contact patches; do not infer actual intimal tears."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ..core.image import ImageVolume
from .interfaces import material_interfaces
from .paths import VesselPath


def _arc_coordinate(point,path):
    a=path.points[:-1]; d=np.diff(path.points,axis=0)
    t=np.clip(np.einsum('ij,ij->i',point-a,d)/np.sum(d*d,axis=1),0,1)
    projection=a+t[:,None]*d
    dist=np.linalg.norm(projection-point,axis=1); k=int(np.argmin(dist))
    return float(path.arc_length[k]+t[k]*np.linalg.norm(d[k])),float(dist[k])


def contact_candidates(tl,fl,*,path=None,max_voxels=8_000_000):
    """Find edge-connected physical contact-face patches of reviewed masks.

    Contact between adjacent labelled voxels is only a candidate: an unresolved
    thin flap, annotation adjacency or partial-volume effect may be present.
    No region is erased or changed and no solver-ready tear volume is created.
    """
    if tl.kind!='mask' or fl.kind!='mask' or tl.shape!=fl.shape or not tl.spatial.same(fl.spatial) or not tl.data.any() or not fl.data.any() or np.any(tl.data.astype(bool)&fl.data.astype(bool)):
        raise ValueError('exclusive aligned nonempty TL and FL masks required')
    if path is not None and not isinstance(path,VesselPath): raise TypeError('reviewed VesselPath required')
    m=ImageVolume(tl.data.astype(np.int32)+2*fl.data.astype(np.int32),tl.spatial,'label')
    complex=material_interfaces(m,max_voxels=max_voxels)
    front=(complex.minus==1)&(complex.plus==2); back=(complex.minus==2)&(complex.plus==1)
    faces=complex.triangles[front|back].copy()
    faces[back[front|back]]=faces[back[front|back],::-1]
    if not len(faces): return {'status':'NO_DIRECT_CONTACT_NOT_PROOF_OF_NO_TEAR','review_required':True,'candidates':[]}
    edges=np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    order=np.lexsort(edges.T[::-1]); sorted_edges=edges[order]
    same=np.all(sorted_edges[:-1]==sorted_edges[1:],axis=1)
    # For nonmanifold junctions link all faces of the same edge; flag separately.
    i,j=order[:-1][same]//3,order[1:][same]//3
    g=coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(faces),len(faces))).tocsr()
    n,labels=connected_components(g,directed=False)
    a,b,c=complex.points[faces].transpose(1,0,2)
    oriented=np.cross(b-a,c-a)/2; area=np.linalg.norm(oriented,axis=1)
    center=(a+b+c)/3; results=[]
    for k in range(n):
        sel=labels==k; total=float(area[sel].sum())
        centroid=(center[sel]*area[sel,None]).sum(axis=0)/total
        normal=oriented[sel].sum(axis=0)/total
        row={'area_mm2':total,'centroid_lps_mm':centroid.tolist(),'triangles':int(sel.sum()),
             'mean_oriented_area_normal':normal.tolist(),'status':'CONTACT_CANDIDATE_REVIEW_REQUIRED'}
        if path is not None:
            s,d=_arc_coordinate(centroid,path); row.update({'centerline_s_mm':s,'distance_to_centerline_mm':d})
        results.append(row)
    results.sort(key=lambda r:(r.get('centerline_s_mm',0),*r['centroid_lps_mm']))
    for i,row in enumerate(results,1): row['candidate_id']=i
    return {'status':'REVIEW_REQUIRED','review_required':True,'method':'direct_voxel_face_contact_not_smooth_orifice',
            'nonmanifold_contact_edges':bool(np.any(same[1:]&same[:-1])),'candidates':results}
