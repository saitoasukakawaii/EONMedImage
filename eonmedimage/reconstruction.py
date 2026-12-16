"""Triangular reconstruction in physical space with explicit orientation and quality checks."""
from dataclasses import dataclass
from functools import lru_cache
from .backend import native
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes as _reference_cubes


@dataclass(frozen=True, eq=False)
class Surface:
    points: np.ndarray
    faces: np.ndarray
    reconstruction_level: float | None = None
    original_duplicate_faces: int = 0
    unused_vertices_compacted: int = 0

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


def _closed_vertex_links(surface):
    """A single closed oriented link per vertex (not only edge incidence)."""
    f=surface.faces
    corners=np.arange(3*len(f)).reshape(-1,3)
    e=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    ce=corners[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    key=np.sort(e,axis=1); order=np.lexsort(key.T[::-1])
    ordered=key[order]
    if len(order)%2 or not np.all(ordered[::2]==ordered[1::2]) or np.any(np.all(ordered[1:-1:2]==ordered[2::2],axis=1)):
        raise ValueError('fallback surface is not closed edge manifold')
    a,b=order[::2],order[1::2]
    if not np.array_equal(e[a],e[b,::-1]): raise ValueError('fallback surface orientation conflict')
    i=ce[a].ravel(); j=ce[b,::-1].ravel()
    graph=coo_matrix((np.ones(len(i),np.int8),(i,j)),shape=(3*len(f),3*len(f)))
    if connected_components(graph,directed=False,return_labels=False)!=len(surface.points):
        raise ValueError('fallback surface has disconnected vertex links')


@lru_cache(maxsize=1)
def _binary_cases():
    """Query the installed reference once for all half-level binary stencils."""
    cases = [()] * 256
    bits = np.arange(8)
    for k in range(1,255):
        cube = ((k >> bits) & 1).reshape(2,2,2)
        p,f,_,_ = _reference_cubes(cube,.5,allow_degenerate=False,gradient_direction='ascent')
        if not np.array_equal(2*p,np.rint(2*p)):
            raise ValueError("Unexpected binary marching-cubes stencil.")
        codes = (2*p).astype(int) @ [9,3,1]
        cases[k] = tuple(codes[f].ravel().tolist())
    return tuple(cases)


def marching_cubes(field,level):
    """Extract vertices and faces of a padded binary field with outward winding."""
    if native is not None and level==.5:
        return native.binary_surface(field,_binary_cases())
    return _reference_cubes(field,level,allow_degenerate=False,gradient_direction="ascent")[:2]


def mask_to_surface(mask):
    if mask.kind!='mask' or not mask.data.any(): raise ValueError('nonempty binary mask required')
    field=np.pad(mask.data.astype(np.uint8),1)
    def raw(level):
        p,f,*_ = marching_cubes(field,level)
        duplicate=len(f)-len(np.unique(np.sort(f,axis=1),axis=0))
        used,local=np.unique(f.ravel(),return_inverse=True)
        unused=len(p)-len(used)
        if unused: p=p[used]; f=local.reshape(-1,3)
        return mask.spatial.world(p-1),f,duplicate,unused
    # Binary samples can produce exact half-level saddle ties. Only the
    # duplicate-face case uses a predetermined infinitesimal foreground
    # tie-break (no per-case threshold tuning or triangle deletion).
    level=.5; p,f,duplicates,unused=raw(level)
    original_duplicates=duplicates
    if duplicates:
        level=.5001
        p,f,duplicates,unused=raw(level)
    if duplicates:
        raise ValueError(f'duplicate triangles remain after fixed isovalue tie-break: {duplicates}')
    if np.linalg.det(mask.spatial.matrix)<0: f=f[:,::-1]
    result=Surface(p,f,level,original_duplicates,unused)
    q=result.quality()
    if q['boundary_edges'] or q['nonmanifold_edges']: raise ValueError('reconstructed surface not closed manifold by edge test')
    if q['signed_volume_mm3']<0: result=Surface(p,f[:,::-1],level,original_duplicates,unused)
    if original_duplicates:
        _closed_vertex_links(result)
        reference=float(np.count_nonzero(mask.data)*np.prod(mask.spatial.spacing))
        if abs(result.quality()['signed_volume_mm3']/reference-1)>.05:
            raise ValueError('isovalue tie-break fails volume gate')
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
    o=np.asarray(origin,float); n=np.asarray(normal,float)
    if o.shape!=(3,) or n.shape!=(3,) or not np.isfinite([o,n]).all() or np.linalg.norm(n)==0: raise ValueError('invalid plane')
    if native is not None:
        return Surface(*native.cut(surface.points,surface.faces,o,n))
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkClipPolyData,vtkCleanPolyData,vtkTriangleFilter
    plane=vtkPlane(); plane.SetOrigin(*o); plane.SetNormal(*(n/np.linalg.norm(n)))
    clip=vtkClipPolyData(); clip.SetInputData(to_vtk(surface)); clip.SetClipFunction(plane)
    clean=vtkCleanPolyData(); clean.SetInputConnection(clip.GetOutputPort()); clean.SetTolerance(0)
    tri=vtkTriangleFilter(); tri.SetInputConnection(clean.GetOutputPort()); tri.PassLinesOff(); tri.PassVertsOff(); tri.Update()
    return from_vtk(tri.GetOutput())

def smooth_surface(surface,cycles=1):
    """Return a new mesh after Taubin passes with every boundary vertex fixed."""
    if type(cycles) is not int or not 1<=cycles<=10:
        raise ValueError("Choose 1–10 smoothing cycles.")
    edges,counts = surface.edges()
    if np.any(counts>2):
        raise ValueError("nonmanifold edge")
    fixed = np.unique(edges[counts==1])
    if native is not None:
        p = native.smooth(surface.points,surface.faces,cycles)
    else:
        p = surface.points.copy()
        a,b = edges.T
        degree = np.bincount(edges.ravel())[:,None]
        for _ in range(cycles):
            for weight in (.5,-.53):
                delta = np.zeros_like(p)
                diff = p[b]-p[a]
                np.add.at(delta,b,-diff)
                np.add.at(delta,a,diff)
                delta[fixed] = 0.
                p += weight*delta/degree
    if not np.array_equal(p[fixed],surface.points[fixed]):
        raise ValueError("Smoothing displaced a boundary vertex.")
    result = Surface(p,surface.faces)
    def normals(mesh):
        a,b,c = mesh.points[mesh.faces].transpose(1,0,2)
        return np.cross(b-a,c-a)
    if np.any(np.einsum("ij,ij->i",normals(result),normals(surface))<=0):
        raise ValueError("Smoothing would invert a face. Reduce the cycle count.")
    return result
