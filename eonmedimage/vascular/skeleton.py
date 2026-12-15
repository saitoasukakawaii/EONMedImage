"""Terminal seed proposals from one lumen. Never infer a flow direction."""
from itertools import product
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from ..backend import native


def _links(points):
    lookup = set(map(tuple,points))
    for i,j in cKDTree(points).query_pairs(1,p=np.inf,output_type="ndarray"):
        a,b = tuple(points[i]),tuple(points[j])
        if sum(x!=y for x,y in zip(a,b))>1:
            corners = product(*[{x,y} for x,y in zip(a,b)])
            if any(q not in (a,b) and q in lookup for q in corners):
                continue
        yield int(i),int(j)


def terminals(skeleton, spatial, min_length_mm):
    if (type(min_length_mm) not in (float,int) or not np.isfinite(min_length_mm)
            or min_length_mm<0):
        raise ValueError("Choose a nonnegative finite minimum branch length.")
    if not 2 <= np.count_nonzero(skeleton) <= 100000:
        raise ValueError("Need 2–100000 skeleton voxels. Check the mask or crop.")
    points = np.argwhere(skeleton)
    links = native.skeleton_edges(skeleton) if native is not None else _links(points)
    neighbors = [[] for _ in points]
    for i,j in links:
        neighbors[i].append(j)
        neighbors[j].append(i)
    seen = {0}
    stack = [0]
    while stack:
        for j in neighbors[stack.pop()]:
            if j not in seen:
                seen.add(j)
                stack.append(j)
    if len(seen)!=len(points) or sum(map(len,neighbors))!=2*(len(points)-1):
        raise ValueError("Skeleton is disconnected or cyclic. Use manual seeds.")
    xyz = spatial.world(points)
    kept,removed = [],[]
    for i,adj in enumerate(neighbors):
        if len(adj)!=1:
            continue
        prev,j = i,adj[0]
        length = float(np.linalg.norm(xyz[j]-xyz[i]))
        while len(neighbors[j])==2:
            a,b = neighbors[j]
            prev,j = j,b if a==prev else a
            length += float(np.linalg.norm(xyz[j]-xyz[prev]))
        row = dict(index_xyz=points[i].tolist(),point_lps_mm=xyz[i].tolist(),
                   terminal_length_mm=length)
        # One pass only. A trunk without junctions has no spurs.
        (removed if len(neighbors[j])>2 and length<min_length_mm else kept).append(row)
    if not 2<=len(kept)<=33:
        raise ValueError("Need 2–33 retained endpoints. Adjust the length or use manual seeds.")
    return dict(endpoints=kept,excluded=removed,minimum_length_mm=float(min_length_mm),
                junction_voxels=sum(len(n)>2 for n in neighbors),voxel_count=len(points))


def propose(mask,min_length_mm=0.):
    if mask.kind!="mask" or mask.data.size>8000000 or label(mask.data)[1]!=1:
        raise ValueError("Select one six-connected lumen of at most 8 million voxels.")
    thin = skeletonize(np.array(mask.data,dtype=bool,order="C",copy=True),method="lee")
    return terminals(thin!=0,mask.spatial,min_length_mm)
