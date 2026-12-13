"""Conforming voxel-face reference complex in LPS/mm, not a smoothed or solver mesh.

Each shared material face is emitted once, with globally shared corner IDs.
The winding points from the lower-index cell (minus) to the higher-index cell
(plus), even for reflected image axes. Background is label zero.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from ..core.image import ImageVolume
from .dissection import Dissection


@dataclass(frozen=True, eq=False)
class InterfaceComplex:
    points: np.ndarray
    triangles: np.ndarray
    minus: np.ndarray
    plus: np.ndarray
    axes: np.ndarray

    def area_mm2(self):
        a,b,c=self.points[self.triangles].transpose(1,0,2)
        return .5*np.linalg.norm(np.cross(b-a,c-a),axis=1)

    def fluid_to_solid(self,fluid_labels,solid_labels):
        """Select once, oriented outward from fluid; preserve global node IDs."""
        if set(fluid_labels)&set(solid_labels): raise ValueError('overlapping phase labels')
        forward=np.isin(self.minus,list(fluid_labels))&np.isin(self.plus,list(solid_labels))
        backward=np.isin(self.plus,list(fluid_labels))&np.isin(self.minus,list(solid_labels))
        faces=self.triangles[forward|backward].copy()
        faces[backward[forward|backward]]=faces[backward[forward|backward],::-1]
        return faces

    def pair_areas(self):
        pairs=np.sort(np.column_stack((self.minus,self.plus)),axis=1)
        unique,index=np.unique(pairs,axis=0,return_inverse=True)
        areas=np.bincount(index.ravel(),weights=self.area_mm2(),minlength=len(unique))
        return {f'{a}:{b}':float(v) for (a,b),v in zip(unique,areas)}


def material_interfaces(labels,*,max_voxels=8_000_000,max_quads=500_000):
    """Extract exact voxel boundaries, including exterior, for a labelled ROI.

    No diagonal or corner contact is interpreted as a material face. This
    staircase reference does not repair non-manifold junctions, smooth walls,
    determine inlet/outlet roles, or guarantee a tetrahedralizable surface.
    """
    if not isinstance(labels,ImageVolume) or labels.kind!='label' or not labels.data.any():
        raise ValueError('nonempty integer label image required')
    if labels.data.size>max_voxels: raise ValueError('crop ROI before interface extraction')
    padded=np.pad(labels.data,1)
    quads=[]; minus=[]; plus=[]; axes=[]; count=0
    for axis in range(3):
        lo=[slice(None)]*3; hi=lo.copy()
        lo[axis]=slice(None,-1); hi[axis]=slice(1,None)
        a=padded[tuple(lo)]; b=padded[tuple(hi)]
        different=a!=b
        count+=int(np.count_nonzero(different))
        if count>max_quads: raise ValueError('interface exceeds quad limit; crop ROI')
        ij=np.argwhere(different)
        if not len(ij): continue
        # Integer lattice of voxel corners; corner i is at voxel index i-0.5.
        corner=ij-1
        corner[:,axis]+=1
        u=np.eye(3,dtype=np.int64)[(axis+1)%3]
        v=np.eye(3,dtype=np.int64)[(axis+2)%3]
        quads.append(np.stack((corner,corner+u,corner+u+v,corner+v),axis=1))
        minus.append(a[different]); plus.append(b[different])
        axes.append(np.full(len(ij),axis,np.uint8))
    lattice,index=np.unique(np.concatenate(quads).reshape(-1,3),axis=0,return_inverse=True)
    q=index.reshape(-1,4)
    tri=q[:,[[0,1,2],[0,2,3]]].reshape(-1,3)
    if np.linalg.det(labels.spatial.direction)<0: tri=tri[:,::-1]
    points=labels.spatial.world(lattice-.5)
    return InterfaceComplex(points,tri,np.repeat(np.concatenate(minus),2),
                            np.repeat(np.concatenate(plus),2),np.repeat(np.concatenate(axes),2))


def dissection_labels(anatomy):
    if not isinstance(anatomy,Dissection): raise TypeError('Dissection required')
    # Revalidate in case an external caller constructed an invalid object.
    anatomy.report()
    data=np.zeros(anatomy.true_lumen.shape,np.int32)
    names={0:'background',1:'true_lumen',2:'false_lumen',3:'flap'}
    for i,k in enumerate(('true_lumen','false_lumen','flap','wall','thrombus'),1):
        image=getattr(anatomy,k)
        if image is not None:
            names[i]=k; data[image.data.astype(bool)]=i
    fluid=[1,2]
    for i,tear in enumerate(anatomy.tears,100):
        data[tear.mask.data.astype(bool)]=i
        names[i]='tear:'+tear.name; fluid.append(i)
    solid=[i for i in (3,4) if i in names]
    return anatomy.true_lumen.with_data(data,'label'),names,fluid,solid


def write_dissection_interfaces(anatomy,path):
    """Portable diagnostic NPZ with shared IDs and explicit phase semantics."""
    labels,names,fluid,solid=dissection_labels(anatomy)
    mesh=material_interfaces(labels)
    meta={'schema':'eonmedimage.voxel-interface-reference','version':1,
          'spatial':labels.spatial.to_dict(),'labels':names,'fluid_labels':fluid,
          'solid_labels':solid,'thrombus_is_separate':5 in names,
          'pair_area_mm2':mesh.pair_areas(),'role':'reference_only_not_solver_mesh'}
    with Path(path).open('xb') as f:
        np.savez_compressed(f,points_mm=mesh.points,triangles=mesh.triangles,
            minus_label=mesh.minus,plus_label=mesh.plus,axis=mesh.axes,
            fluid_to_solid_triangles=mesh.fluid_to_solid(fluid,solid),
            metadata_json=np.array(json.dumps(meta,sort_keys=True,allow_nan=False)))
    return meta
