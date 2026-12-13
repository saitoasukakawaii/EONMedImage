"""Reviewed 1D/3D port identity, geometry and conservation signs.

An anatomical same-domain cap is distinct from an adjacent-domain interface.
For coupling, choose a side explicitly; outward normals must oppose.
"""
import numpy as np
from .native_cardio1d import verify_native


def match_patch_geometry(report,patches,*,reviewed,relation,position_tol_m,area_relative_tol,
                         min_normal_cosine=.95,pairs=None):
    if reviewed is not True or relation not in ('same_anatomical_domain','adjacent_coupled_domain'):
        raise ValueError('explicit reviewed domain relation required')
    if not np.isfinite([position_tol_m,area_relative_tol,min_normal_cosine]).all() or position_tol_m<=0 or not 0<area_relative_tol<1 or not 0<min_normal_cosine<=1:
        raise ValueError('invalid crosswalk tolerances')
    ports=report['ports']; by_tag={p['patch_tag']:p for p in patches}
    by_node={p['native_node']:p for p in ports}
    if len(by_tag)!=len(patches) or len(by_node)!=len(ports) or len({p['patch_tag'] for p in ports})!=len(ports):
        raise ValueError('duplicate mesh/native port identities')
    if pairs is None:
        if set(by_tag)!={p['patch_tag'] for p in ports}:
            raise ValueError('one explicit mesh patch per 1D port required')
        pairs=[{'native_node':p['native_node'],'mesh_tag':p['patch_tag']} for p in ports]
    if not isinstance(pairs,list) or not pairs or any(not isinstance(x,dict) or set(x)!={'native_node','mesh_tag'} or type(x['native_node'])!=int or type(x['mesh_tag'])!=int for x in pairs):
        raise ValueError('explicit native_node and mesh_tag pairs required')
    if len({x['native_node'] for x in pairs})!=len(pairs) or len({x['mesh_tag'] for x in pairs})!=len(pairs) or any(x['native_node'] not in by_node or x['mesh_tag'] not in by_tag for x in pairs):
        raise ValueError('ambiguous or unknown paired port')
    if relation=='same_anatomical_domain' and ({x['native_node'] for x in pairs}!=set(by_node) or {x['mesh_tag'] for x in pairs}!=set(by_tag)):
        raise ValueError('same-domain audit requires complete port coverage')
    result=[]; sign=1 if relation=='same_anatomical_domain' else -1
    for pair in pairs:
        p=by_node[pair['native_node']]
        patch=by_tag[pair['mesh_tag']]; center=np.asarray(patch['center_lps_m'],float)
        normal=np.asarray(patch['outward_normal_lps'],float)
        area=float(patch['area_m2'])
        if center.shape!=(3,) or normal.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(normal).all() or not np.isfinite(area) or area<=0 or abs(np.linalg.norm(normal)-1)>1e-8:
            raise ValueError('invalid mesh patch geometry')
        distance=float(np.linalg.norm(center-p['point_lps_m']))
        cosine=float(normal@np.asarray(p['outward_axis_lps']))
        err=abs(area/p['reference_area_m2']-1)
        if distance>position_tol_m or err>area_relative_tol or sign*cosine<min_normal_cosine:
            raise ValueError('port geometry/sign mismatch for tag '+str(p['patch_tag']))
        result.append({'patch_tag':p['patch_tag'],'mesh_tag':pair['mesh_tag'],'native_node':p['native_node'],'branch_id':p['branch_id'],
                       'end':p['end'],'center_distance_m':distance,'relative_area_error':err,
                       'outward_normal_cosine':cosine,'mesh_outward_to_native_outward_sign':sign,
                       'pressure_transfer_sign':1,'mesh_area_m2':area})
    return {'schema':'eonmedimage.port-crosswalk','version':1,'relation':relation,'units':'SI',
            'ports':result,'unpaired_native_nodes':sorted(set(by_node)-{x['native_node'] for x in pairs}),
            'unpaired_mesh_tags':sorted(set(by_tag)-{x['mesh_tag'] for x in pairs}),'scope':'geometric identification and sign convention; no coupled solver convergence claim'}


def mesh_patch_geometry(directory):
    """Derive SI patch areas and normals from a verified fluid mesh.

    Check triangle orientation against actual owning tetrahedra rather than
    assuming file order. Only planar, connected inlet/outlet patches qualify.
    """
    from pathlib import Path
    import meshio
    from eonmesh.bundle import check
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    root=Path(directory); check(root)
    source=root/'fluid.msh'
    if not source.is_file(): raise ValueError('verified fluid.msh required')
    m=meshio.read(source); tri=m.get_cells_type('triangle')
    tags=m.get_cell_data('gmsh:physical','triangle')
    tets=m.get_cells_type('tetra')
    if not len(tets): raise ValueError('Tet4 fluid mesh required')
    # Index only boundary faces of interest; verify each has a single owner.
    wanted=(tags==1)|(tags==2)|(tags>=100)
    face_owners={tuple(sorted(map(int,f))):[] for f in tri[wanted]}
    if len(face_owners)!=int(wanted.sum()): raise ValueError('duplicate port triangles')
    for t in tets:
        for k in range(4):
            key=tuple(sorted(map(int,np.delete(t,k))))
            if key in face_owners: face_owners[key].append(int(t[k]))
    results=[]
    for tag in sorted(set(tags[wanted].tolist())):
        f=tri[tags==tag]; a,b,c=m.points[f].transpose(1,0,2)
        va=np.cross(b-a,c-a)/2
        for i,row in enumerate(f):
            owner=face_owners[tuple(sorted(map(int,row)))]
            if len(owner)!=1: raise ValueError('port triangle must have one fluid owner')
            if np.dot(va[i],m.points[owner[0]]-a[i])>0: va[i]*=-1
        area=np.linalg.norm(va,axis=1); total=float(area.sum()); vector=va.sum(axis=0); norm=np.linalg.norm(vector)
        if not np.isfinite(area).all() or np.any(area<=0) or not np.isfinite(norm) or norm/total<1-1e-6: raise ValueError('port is not a consistent planar patch')
        normal=vector/norm; centers=(a+b+c)/3; center=np.sum(centers*area[:,None],axis=0)/total
        ids,local=np.unique(f.ravel(),return_inverse=True)
        if np.max(abs((m.points[ids]-center)@normal))>1e-7: raise ValueError('port plane tolerance exceeded')
        # Edge-connectedness, not merely a common corner.
        e=np.sort(local.reshape(-1,3)[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        order=np.lexsort(e.T[::-1]); same=np.all(e[order[:-1]]==e[order[1:]],axis=1)
        i,j=order[:-1][same]//3,order[1:][same]//3
        if connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(len(f),len(f))),directed=False,return_labels=False)!=1:
            raise ValueError('disconnected mesh patch; split and review')
        results.append({'patch_tag':int(tag),'center_lps_m':center.tolist(),'outward_normal_lps':normal.tolist(),'area_m2':total})
    if not results: raise ValueError('no tagged fluid ports')
    return results


def crosswalk(native_directory,mesh_directory,spec):
    from pathlib import Path
    from .bundle import digest
    report=verify_native(native_directory)
    out=match_patch_geometry(report,mesh_patch_geometry(mesh_directory),**spec)
    out.update({'native_manifest_sha256':digest(Path(native_directory)/'manifest.json'),
                'fluid_mesh_sha256':digest(Path(mesh_directory)/'fluid.msh')})
    return out
