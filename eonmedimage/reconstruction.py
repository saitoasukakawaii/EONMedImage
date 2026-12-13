"""Triangular reconstruction in physical space with explicit orientation and quality checks."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes


@dataclass(frozen=True, eq=False)
class Surface:
    points: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        p=np.array(self.points,float,copy=True); raw=np.asarray(self.faces)
        if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all() or raw.dtype.kind not in 'iu' or raw.ndim!=2 or raw.shape[1]!=3 or not len(raw) or raw.min()<0 or raw.max()>=len(p):
            raise ValueError('invalid triangular surface')
        f=np.array(raw,np.int64,copy=True)
        a,b,c=p[f].transpose(1,0,2)
        degenerate=int(np.count_nonzero(np.linalg.norm(np.cross(b-a,c-a),axis=1)<=1e-12))
        duplicate=len(f)-len(np.unique(np.sort(f,axis=1),axis=0))
        unused=len(p)-len(np.unique(f))
        if degenerate or duplicate or unused:
            raise ValueError(f'invalid surface elements: degenerate={degenerate}, duplicate={duplicate}, unused={unused}')
        p.setflags(write=False); f.setflags(write=False)
        object.__setattr__(self,'points',p); object.__setattr__(self,'faces',f)

    def edges(self):
        e=self.faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        return np.unique(np.sort(e,axis=1),axis=0,return_counts=True)

    def quality(self):
        edges,counts=self.edges(); p,f=self.points,self.faces
        a,b,c=p[f].transpose(1,0,2); o=p.mean(axis=0)
        vol=float(np.einsum('ij,ij->i',a-o,np.cross(b-o,c-o)).sum()/6)
        graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(p),len(p)))
        components=int(connected_components(graph,directed=False,return_labels=False))
        return {'points':len(p),'triangles':len(f),'components':components,'boundary_edges':int((counts==1).sum()),'nonmanifold_edges':int((counts>2).sum()),'area_mm2':float(np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2),'signed_volume_mm3':vol if np.all(counts==2) else None}

    def boundary_loops(self):
        e,c=self.edges()
        if (c>2).any(): raise ValueError('nonmanifold edge')
        adj={}
        for a,b in e[c==1]:
            adj.setdefault(int(a),[]).append(int(b)); adj.setdefault(int(b),[]).append(int(a))
        if any(len(v)!=2 for v in adj.values()): raise ValueError('boundary is not a collection of simple cycles')
        loops=[]; remaining=set(adj)
        while remaining:
            start=min(remaining); loop=[start]; prev=start; cur=min(adj[start]); remaining.remove(start)
            while cur!=start:
                if cur not in remaining: raise ValueError('invalid boundary cycle')
                remaining.remove(cur); loop.append(cur); nxt=next(x for x in adj[cur] if x!=prev); prev,cur=cur,nxt
            loops.append(np.array(loop,int))
        return sorted(loops,key=lambda l:tuple(self.points[l].mean(axis=0)))


def mask_to_surface(mask):
    if mask.kind!='mask' or not mask.data.any(): raise ValueError('nonempty binary mask required')
    # Padding makes border truncation explicit as a closed cap at half voxel.
    p,f,_,_=marching_cubes(np.pad(mask.data.astype(np.uint8),1),0.5,allow_degenerate=False,gradient_direction='ascent')
    # Some Lewiner outputs retain unused vertices after degeneracy filtering.
    # Compact only unreferenced indices. All oriented triangle coordinates,
    # vertex identities of incident faces and topology remain exactly unchanged.
    used,local=np.unique(f.ravel(),return_inverse=True)
    if len(used)!=len(p):
        p=p[used]; f=local.reshape(-1,3)
    p=mask.spatial.world(p-1)
    if np.linalg.det(mask.spatial.matrix)<0: f=f[:,::-1]
    result=Surface(p,f)
    q=result.quality()
    if q['boundary_edges'] or q['nonmanifold_edges']: raise ValueError('reconstructed surface not closed manifold by edge test')
    if q['signed_volume_mm3']<0: result=Surface(p,f[:,::-1])
    return result


def write_obj(surface,path):
    with open(path,'x',encoding='utf-8') as f:
        f.write('# LPS mm; physical coordinates\n')
        for p in surface.points: f.write('v %.17g %.17g %.17g\n'%tuple(p))
        for t in surface.faces: f.write('f %d %d %d\n'%tuple(t+1))


def to_vtk(surface):
    try:
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray,vtkPolyData
        from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
    except ImportError as exc: raise RuntimeError('install eonmedimage[geometry]') from exc
    p=vtkPoints(); p.SetData(numpy_to_vtk(np.ascontiguousarray(surface.points),deep=True))
    from vtkmodules.vtkCommonCore import vtkIdTypeArray
    dtype=np.int64 if vtkIdTypeArray().GetDataTypeSize()==8 else np.int32
    cells=vtkCellArray(); cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*len(surface.faces)+1,3,dtype=dtype),deep=True),numpy_to_vtkIdTypeArray(surface.faces.ravel().astype(dtype),deep=True))
    out=vtkPolyData(); out.SetPoints(p); out.SetPolys(cells); return out


def from_vtk(poly):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    cells=poly.GetPolys(); offsets=vtk_to_numpy(cells.GetOffsetsArray())
    if poly.GetNumberOfCells()!=poly.GetNumberOfPolys() or not np.all(np.diff(offsets)==3) or not poly.GetNumberOfPolys(): raise ValueError('expected nonempty triangular polydata')
    return Surface(vtk_to_numpy(poly.GetPoints().GetData()),vtk_to_numpy(cells.GetConnectivityArray()).reshape(-1,3))


def write_vtp(surface,path,face_tags=None):
    from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter
    from vtkmodules.util.numpy_support import numpy_to_vtk
    poly=to_vtk(surface)
    if face_tags is not None:
        tags=np.asarray(face_tags)
        if tags.shape!=(len(surface.faces),) or tags.dtype.kind not in 'iu': raise ValueError('invalid face tags')
        arr=numpy_to_vtk(tags.astype(np.int32),deep=True); arr.SetName('ModelFaceID'); poly.GetCellData().AddArray(arr)
    w=vtkXMLPolyDataWriter(); w.SetFileName(str(path)); w.SetInputData(poly)
    if w.Write()!=1: raise IOError('VTP write failed')


def clip_plane(surface,origin,normal):
    """Keep positive half-space of a user-specified physical cutting plane."""
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkClipPolyData,vtkCleanPolyData,vtkTriangleFilter
    o=np.asarray(origin,float); n=np.asarray(normal,float)
    if o.shape!=(3,) or n.shape!=(3,) or not np.isfinite([o,n]).all() or np.linalg.norm(n)==0: raise ValueError('invalid plane')
    plane=vtkPlane(); plane.SetOrigin(*o); plane.SetNormal(*(n/np.linalg.norm(n)))
    clip=vtkClipPolyData(); clip.SetInputData(to_vtk(surface)); clip.SetClipFunction(plane)
    clean=vtkCleanPolyData(); clean.SetInputConnection(clip.GetOutputPort()); clean.SetTolerance(0)
    tri=vtkTriangleFilter(); tri.SetInputConnection(clean.GetOutputPort()); tri.PassLinesOff(); tri.PassVertsOff(); tri.Update()
    return from_vtk(tri.GetOutput())
