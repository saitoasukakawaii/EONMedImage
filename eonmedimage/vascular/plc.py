"""Joint material PLC, collision-gated smoothing and actual constrained TetGen.

Research geometry only. The surface is the common piecewise-linear boundary
of the reference tetrahedra, never independent marching-cubes surfaces.
"""
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .tetmesh import LabelledTet, boundary_tags, _FACES


def complex_faces(mesh):
    """One triangle per material transition or exterior; oriented owner first."""
    internal,left,right=mesh.contacts()
    return (np.vstack((internal,mesh.exterior_faces)),
            np.r_[left,mesh.exterior_labels],np.r_[right,np.zeros(len(mesh.exterior_faces),int)])


def collision_gate(points,faces):
    """Use EONMesh's real libigl/CGAL detect-only path; no approximate fallback."""
    try:
        from eonmesh.collision import check_intersections
    except ImportError as exc:
        raise RuntimeError('install pinned EONMesh[surface] for exact collision check') from exc
    check_intersections(points,faces,context='medical material PLC')


def audit_complex(mesh):
    faces,left,right=complex_faces(mesh)
    collision_gate(mesh.points,faces)
    a,b,c=mesh.points[faces].transpose(1,0,2)
    areas=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    pairs=np.sort(np.column_stack((left,right)),axis=1)
    ids,inv=np.unique(pairs,axis=0,return_inverse=True)
    # Check each material's oriented closed surface. Triple lines are allowed
    # in the union, but a single material must have a closed edge manifold.
    result={}
    for label in np.unique(mesh.labels):
        forward=left==label; backward=right==label
        f=np.vstack((faces[forward],faces[backward,::-1]))
        edge=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        keys=np.sort(edge,axis=1); order=np.lexsort(keys.T[::-1]); key=keys[order]
        same=np.all(key[1:]==key[:-1],axis=1)
        if np.any(same[1:]&same[:-1]) or not np.all(np.r_[False,same]|np.r_[same,False]):
            raise ValueError(f'material {label} has nonmanifold or open edges')
        if np.any((edge[order[:-1][same],0]<edge[order[:-1][same],1])==
                  (edge[order[1:][same],0]<edge[order[1:][same],1])):
            raise ValueError(f'material {label} inconsistent face orientation')
        result[str(label)]={'triangles':len(f)}
    return {'triangles':len(faces),'collision_free':True,'materials':result,
            'pair_area_mm2':{f'{a}:{b}':float(v) for (a,b),v in zip(ids,np.bincount(inv.ravel(),weights=areas))},
            'scope':'CGAL triangle intersections and oriented material edge closure; not clinical geometry'}


def smooth_joint(mesh,rules,*,iterations=3,relaxation=.2,max_displacement_mm=.1,
                 max_label_volume_change=.05,min_mean_ratio=.03):
    """Simultaneous outer wall/internal interface smoothing with collision gates.

    Lock inlet/outlet/solid-end nodes and every multi-material junction.
    Check all material triangles, local positive tetrahedra and per-label volume
    after each trial, including the exterior. No independent surface remeshing.
    """
    values=(relaxation,max_displacement_mm,max_label_volume_change,min_mean_ratio)
    if type(iterations)!=int or not 0<=iterations<=100 or not np.isfinite(values).all() or not 0<relaxation<=1 or not max_displacement_mm>0 or not 0<=max_label_volume_change<1 or not 0<min_mean_ratio<=1:
        raise ValueError('invalid joint smoothing controls')
    audit_complex(mesh)
    faces,left,right=complex_faces(mesh); n=len(mesh.points)
    pairs=np.sort(np.column_stack((left,right)),axis=1)
    _,inv=np.unique(pairs,axis=0,return_inverse=True)
    inc=np.unique(np.column_stack((faces.ravel(),np.repeat(inv.ravel(),3))),axis=0)
    pair_count=np.bincount(inc[:,0],minlength=n)
    node_labels=np.unique(np.column_stack((mesh.cells.ravel(),np.repeat(mesh.labels,4))),axis=0)
    label_count=np.bincount(node_labels[:,0],minlength=n)
    ext=np.zeros(n,bool); ext[np.unique(mesh.exterior_faces)]=True
    free=(pair_count==1)&(label_count==np.where(ext,1,2))
    tags=boundary_tags(mesh,rules)
    fixed=np.unique(mesh.exterior_faces[tags!=14])
    free[fixed]=False
    edges=np.unique(np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    i,j=edges.T
    graph=coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr()
    degree=np.asarray(graph.sum(axis=1)).ravel()
    p=mesh.points.copy(); v0,q0=mesh.metrics()
    if not np.isfinite(v0).all() or not np.isfinite(q0).all() or min(v0)<=0 or min(q0)<min_mean_ratio: raise ValueError('invalid reference quality')
    labels,idx=np.unique(mesh.labels,return_inverse=True); idx=idx.ravel()
    volumes=np.bincount(idx,weights=v0)
    accepted=[]; rejected=0; collision_rejected=0
    for _ in range(iterations):
        if not free.any(): break
        delta=np.zeros_like(p); delta[free]=(graph@p)[free]/degree[free,None]-p[free]
        if np.max(np.linalg.norm(delta[free],axis=1))<1e-12: break
        step=relaxation
        for _ in range(16):
            trial=p+step*delta
            if np.max(np.linalg.norm(trial-mesh.points,axis=1))<=max_displacement_mm:
                v,q=mesh.metrics(trial); drift=np.bincount(idx,weights=v)/volumes-1
                if np.isfinite(v).all() and np.isfinite(q).all() and min(v)>0 and min(q)>=min_mean_ratio and max(abs(drift))<=max_label_volume_change+1e-12:
                    try:
                        collision_gate(trial,faces)
                    except ValueError:
                        collision_rejected+=1
                    else:
                        p=trial; accepted.append(float(step)); break
            step*=.5; rejected+=1
        else: break
    out=LabelledTet(p,mesh.cells,mesh.labels,mesh.lattice,mesh.exterior_faces,mesh.exterior_labels)
    audit=audit_complex(out); v,q=out.metrics()
    displacement=np.linalg.norm(p-mesh.points,axis=1)
    return out,{'accepted_steps':accepted,'rejected_trials':rejected,'collision_rejected_trials':collision_rejected,
                'moved_exterior_nodes':int(np.count_nonzero(ext&(displacement>1e-12))),
                'moved_internal_nodes':int(np.count_nonzero(~ext&(displacement>1e-12))),
                'max_displacement_mm':float(displacement.max()),'fixed_port_nodes':len(fixed),
                'min_mean_ratio_before':float(q0.min()),'min_mean_ratio_after':float(q.min()),
                'max_label_volume_change':float(max(abs(np.bincount(idx,weights=v)/volumes-1))),
                'collision':audit}


def _face_incidence(cells):
    raw=cells[:,_FACES].reshape(-1,3); key=np.sort(raw,axis=1)
    order=np.lexsort(key.T[::-1])
    same=np.all(key[order[:-1]]==key[order[1:]],axis=1)
    if np.any(same[1:]&same[:-1]): raise ValueError('nonmanifold tetrahedral face')
    a,b=order[:-1][same],order[1:][same]
    outer=order[~(np.r_[False,same]|np.r_[same,False])]
    return raw,a,b,outer


def remesh_tetgen(mesh,rules,path,*,max_volume_mm3=.08,min_mean_ratio=.005):
    """Actual multi-region TetGen PLC fill, no boundary splitting.

    Seeds are tetrahedron centroids from each face-connected reference material
    component. Reconcile exact facets, original component volumes and tags;
    reject unsupported cavities or changed boundaries. Use trusted reviewed ROI.
    """
    if not np.isfinite([max_volume_mm3,min_mean_ratio]).all() or max_volume_mm3<=0 or not 0<min_mean_ratio<=1:
        raise ValueError('invalid TetGen controls')
    audit_complex(mesh)
    import tetgen
    from eonmesh.quality import analyze
    from eonmesh.domains import label_faces,split,interface_pairs
    from eonmesh.topology import audit_domains
    faces,left,right=complex_faces(mesh); tags=boundary_tags(mesh,rules)
    raw,a,b,outer=_face_incidence(mesh.cells)
    same=mesh.labels[a//4]==mesh.labels[b//4]; i=a[same]//4; j=b[same]//4
    graph=coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(mesh.cells),len(mesh.cells))).tocsr()
    count,comp=connected_components(graph,directed=False)
    oldvol,_=mesh.metrics()
    used,local=np.unique(faces.ravel(),return_inverse=True); local=local.reshape(-1,3)
    # Distinct facet markers protect original exterior tags and material pairs.
    generator=tetgen.TetGen(mesh.points[used],local.astype(np.int32),np.arange(1,len(faces)+1,dtype=np.int32))
    label_by_component={}; volume_by_component={}
    for k in range(count):
        indices=np.flatnonzero(comp==k); first=indices[0]
        cid=k+1; label_by_component[cid]=int(mesh.labels[first]); volume_by_component[cid]=float(oldvol[indices].sum())
        generator.add_region(cid,mesh.points[mesh.cells[first]].mean(axis=0),max_volume_mm3)
    xyz,cells,attr,_=generator.tetrahedralize(order=1,plc=True,quality=True,
            regionattrib=True,varvolume=True,nobisect=True,nomergefacet=True,
            nomergevertex=True,zeroindex=True,facesout=True,minratio=2.,quiet=True,steinerleft=100000)
    cells=np.asarray(cells,dtype=np.int64); xyz=np.asarray(xyz,float)
    attr=np.asarray(attr).ravel()
    if len(attr)!=len(cells) or not np.isfinite(attr).all() or not np.all(attr==np.rint(attr)) or set(attr)!=set(label_by_component):
        raise ValueError('TetGen lost or introduced a material component')
    comp2=attr.astype(int); labels=np.array([label_by_component[k] for k in comp2])
    pa,pb,pc,pd=xyz[cells].transpose(1,0,2)
    det=np.einsum('ij,ij->i',pb-pa,np.cross(pc-pa,pd-pa))
    cells[det<0]=cells[det<0][:,[1,0,2,3]]
    anatomy=np.where(labels>=100,5,labels)
    regions=np.where(np.isin(anatomy,[1,2,5]),10,20)
    qa=analyze(xyz,cells,regions,min_mean_ratio=min_mean_ratio)
    for k,v in volume_by_component.items():
        if not np.isclose(qa.volumes[comp2==k].sum(),v,rtol=1e-7,atol=1e-10):
            raise ValueError('TetGen material volume changed')
    # Verify exactly the same facets with the same adjacent labels, not only area.
    old={tuple(p):int(i) for i,p in enumerate(mesh.points)}
    ids=np.array([old.get(tuple(p),-1) for p in xyz])
    def key(f,l,r): return (tuple(sorted(map(int,f))),min(int(l),int(r)),max(int(l),int(r)))
    expected={key(f,l,r) for f,l,r in zip(faces,left,right)}
    raw,a,b,outer=_face_incidence(cells)
    diff=labels[a//4]!=labels[b//4]; a,b=a[diff],b[diff]
    actual_faces=np.vstack((raw[a],raw[outer]))
    mapped=ids[actual_faces]
    if (mapped<0).any(): raise ValueError('TetGen split protected material facet')
    actual={key(f,l,r) for f,l,r in zip(mapped,np.r_[labels[a//4],labels[outer//4]],np.r_[labels[b//4],np.zeros(len(outer),int)])}
    if actual!=expected or len(actual)!=len(actual_faces):
        raise ValueError('TetGen material PLC facets changed')
    oldtags={tuple(sorted(map(int,f))):int(tag) for f,tag in zip(mesh.exterior_faces,tags)}
    exterior=raw[outer]; etags=np.array([oldtags[tuple(sorted(ids[f]))] for f in exterior])
    # Reuse EONMesh topology and exact node pairing before publication.
    outtags=label_faces(qa,{tuple(sorted(map(int,f))):int(tag) for f,tag in zip(exterior,etags)})
    domains=split(xyz,cells,regions,qa,outtags)
    if not audit_domains(domains)['strict_pass']: raise ValueError('TetGen domains fail strict topology')
    pairs=interface_pairs(*domains,tolerance=1e-7)  # 1e-10 m in mm coordinates
    with Path(path).open('xb') as f:
        np.savez_compressed(f,format=np.array(1),points=xyz,cells=cells,anatomy=anatomy,
                            exterior_faces=exterior,exterior_tags=etags)
    return {'backend':'TetGen','material_components':count,'reference_tetrahedra':len(mesh.cells),
            'tetrahedra':len(cells),'interface_nodes':len(pairs),'min_mean_ratio':float(qa.mean_ratio.min()),
            'protected_facets':len(expected),'component_volume_relative_tolerance':1e-7,
            'scope':'exact protected PLC facets and volume; research reference geometry'}
