"""Seed-constrained image paths, physical radii and optional VMTK surface backend."""
from dataclasses import dataclass
import numpy as np
from ..backend import native
from scipy.ndimage import distance_transform_edt
from skimage.graph import MCP_Geometric
from ..segmentation import seed_index


@dataclass(frozen=True, eq=False)
class VesselPath:
    points: np.ndarray
    radii: np.ndarray | None = None

    def __post_init__(self):
        p=np.array(self.points,float,copy=True)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<2 or not np.isfinite(p).all() or (np.linalg.norm(np.diff(p,axis=0),axis=1)<=1e-10).any(): raise ValueError('distinct finite path points required')
        p.setflags(write=False); object.__setattr__(self,'points',p)
        if self.radii is not None:
            r=np.array(self.radii,float,copy=True)
            if r.shape!=(len(p),) or not np.isfinite(r).all() or (r<=0).any(): raise ValueError('positive physical radii required')
            r.setflags(write=False); object.__setattr__(self,'radii',r)

    @property
    def arc_length(self):
        if native is not None:
            return native.arc_length(self.points)
        return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.points,axis=0),axis=1))]

    def resample(self,step_mm):
        if not np.isfinite(step_mm) or step_mm<=0: raise ValueError('positive step required')
        s=self.arc_length; t=np.linspace(0,s[-1],int(np.ceil(s[-1]/step_mm))+1)
        return VesselPath(np.column_stack([np.interp(t,s,x) for x in self.points.T]), None if self.radii is None else np.interp(t,s,self.radii))


def image_paths(mask,source_lps,targets_lps,*,max_voxels=8_000_000):
    """MCP geometric cost 1/r², six-neighbour topology and physical sampling."""
    if mask.kind!='mask' or not mask.data.any(): raise ValueError('nonempty mask required')
    if mask.data.size>max_voxels: raise ValueError('crop the image before path extraction')
    inside=mask.data.astype(bool,copy=False)
    source=seed_index(mask,source_lps); targets=[seed_index(mask,t) for t in targets_lps]
    if not targets or source in targets or len(set(targets))!=len(targets) or not all(inside[p] for p in [source,*targets]): raise ValueError('distinct lumen source and targets required')
    if native is not None:
        radius, lines = native.routes(inside,mask.spatial.spacing,source,targets)
        return [VesselPath(mask.spatial.world(np.column_stack(np.unravel_index(line,mask.shape))),
                           radius.ravel()[line]) for line in lines]
    radius=distance_transform_edt(np.pad(inside,1),sampling=mask.spatial.spacing)[1:-1,1:-1,1:-1]
    cost=np.full(mask.shape,np.inf); cost[inside]=1/radius[inside]**2
    graph=MCP_Geometric(cost,fully_connected=False,sampling=tuple(mask.spatial.spacing))
    total,_=graph.find_costs([source],ends=targets)
    result=[]
    for target in targets:
        if not np.isfinite(total[target]): raise ValueError('disconnected target')
        ijk=np.asarray(graph.traceback(target),int)
        result.append(VesselPath(mask.spatial.world(ijk),radius[tuple(ijk.T)]))
    return result


def vmtk_paths(surface,source_ids,target_ids):
    """Optional external VMTK: explicit surface point IDs, no silent fallback.

    The caller supplies IDs appropriate to the VMTK point-list seed selector.
    Requires a compatible VMTK + VTK environment, normally conda-forge.
    """
    try:
        from vmtk import vmtkscripts
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from ..reconstruction import to_vtk
    except ImportError as exc: raise RuntimeError('install a compatible VMTK/VTK environment; see docs/backends.md') from exc
    source_ids,target_ids=list(source_ids),list(target_ids)
    ids=source_ids+target_ids
    if not source_ids or not target_ids or len(set(ids))!=len(ids) or any(type(i)!=int or i<0 or i>=len(surface.points) for i in ids): raise ValueError('valid distinct VMTK point IDs required')
    task=vmtkscripts.vmtkCenterlines(); task.Surface=to_vtk(surface); task.SeedSelectorName='idlist'; task.SourceIds=source_ids; task.TargetIds=target_ids; task.CheckNonManifold=1; task.Execute()
    poly=task.Centerlines
    if poly is None or not poly.GetNumberOfPoints(): raise ValueError('VMTK returned no centerline points')
    arr=poly.GetPointData().GetArray('MaximumInscribedSphereRadius')
    if arr is None or not poly.GetNumberOfLines(): raise ValueError('VMTK returned no valid radius paths')
    pts=vtk_to_numpy(poly.GetPoints().GetData()); radii=vtk_to_numpy(arr)
    result=[]
    if poly.GetNumberOfCells()!=poly.GetNumberOfLines(): raise ValueError('unexpected nonline VMTK cells')
    for i in range(poly.GetNumberOfCells()):
        cell=poly.GetCell(i); seq=np.array([cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())],dtype=np.int64)
        result.append(VesselPath(pts[seq],radii[seq]))
    return result
