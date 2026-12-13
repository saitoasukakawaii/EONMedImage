"""Prepare explicit, fixed-core pressure ports for the candidate native FSI adapter.

A conventional vessel cap intersects the deformable fluid-solid interface.
The current external-window ABI rejects ANY interface node on a pressure
face, even if that node is clamped. A reviewed alternative boundary model
can constrain a cap annulus and expose only its interior triangles. This
changes the boundary condition and effective port area, not the geometry.
Never mutate the verified EONMesh source bundle or claim equivalence.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .bundle import digest,dump_json

UPSTREAM={
    'eonsim_base':'04eaf9c7c67f3779a50cffded95d22808c7bb5ac',
    'coupling_candidate':'257f2ca36665e2135e3ee409b134e408e98631ec',
    'adapter_scope':'candidate ordered fixed-port BE pressure windows; not moving ports'
}


def _json(path):
    def unique(pairs):
        obj=dict(pairs)
        if len(obj)!=len(pairs):raise ValueError('duplicate JSON key')
        return obj
    def reject(s):raise ValueError('nonfinite JSON number')
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique,parse_constant=reject)


def _face_geometry(p,f):
    a,b,c=p[f].transpose(1,0,2)
    vec=np.cross(b-a,c-a)/2
    area=np.linalg.norm(vec,axis=1)
    if not np.isfinite(area).all() or np.any(area<=0):
        raise ValueError('degenerate port triangle')
    return vec,area,(a+b+c)/3


def _one_patch(f):
    e=np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    idx=np.lexsort(e.T[::-1]);same=np.all(e[idx[1:]]==e[idx[:-1]],axis=1)
    if np.any(same[1:]&same[:-1]):raise ValueError('nonmanifold pressure core')
    i,j=idx[:-1][same]//3,idx[1:][same]//3
    g=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(f),len(f)))
    if connected_components(g,directed=False,return_labels=False)!=1:
        raise ValueError('disconnected pressure core; review separate ports')


def fixed_port_plan(points,faces,tags,interface_nodes,clamped_shared_nodes,*,
                    pressure_tags,reviewed,cap_policy,minimum_area_fraction,
                    reserved_tags=(),planarity_tol_m=1e-8):
    """Deterministically relabel only explicitly reviewed cap annuli.

    All original pressure-cap nodes remain fixed in mesh displacement.
    Annuli impose zero fluid velocity. The retained pressure core is not
    a rigid cuff and is not physically equivalent to the original cap.
    """
    p=np.asarray(points,float); f=np.asarray(faces); tags=np.asarray(tags)
    if reviewed is not True or cap_policy not in ('strict','reviewed_clamped_annulus'):
        raise ValueError('explicit reviewed fixed-port boundary model required')
    if not np.isfinite([minimum_area_fraction,planarity_tol_m]).all() or not 0<minimum_area_fraction<=1 or planarity_tol_m<=0:
        raise ValueError('invalid fixed port area/plane tolerance')
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(p) or tags.shape!=(len(f),) or tags.dtype.kind not in 'iu':
        raise ValueError('finite triangular mesh boundary required')
    if not isinstance(pressure_tags,list) or not pressure_tags or any(type(t)!=int or t not in (1,2) and not 100<=t<=2147483647 for t in pressure_tags) or len(set(pressure_tags))!=len(pressure_tags):
        raise ValueError('ordered unique fluid pressure tags required')
    if set(tags)!={3,*pressure_tags}:raise ValueError('all original fluid caps must be explicitly assigned')
    interface=np.asarray(interface_nodes); clamp=np.asarray(clamped_shared_nodes)
    if interface.ndim!=1 or clamp.ndim!=1 or interface.dtype.kind not in 'iu' or clamp.dtype.kind not in 'iu' or len(interface)==0 or interface.min()<0 or interface.max()>=len(p) or not set(clamp)<=set(interface):
        raise ValueError('explicit verified shared-node and clamp map required')
    if not np.array_equal(np.unique(interface),np.unique(f[tags==3])):
        raise ValueError('interface node map differs from verified mesh')
    updated=tags.copy();used=set(map(int,tags))|set(map(int,reserved_tags));next_tag=2_000_000_000
    rows=[];rim_tags=[]
    all_rim_nodes=set()
    core_faces=[]
    for tag in pressure_tags:
        ids=np.flatnonzero(tags==tag);cap=f[ids]
        vec,area,centers=_face_geometry(p,cap);normal=vec.sum(axis=0);total=float(area.sum())
        if np.linalg.norm(normal)/total<1-1e-8:raise ValueError('original cap not consistently oriented planar')
        normal=normal/np.linalg.norm(normal);center=np.sum(centers*area[:,None],axis=0)/total
        if np.max(abs((p[np.unique(cap)]-center)@normal))>planarity_tol_m:
            raise ValueError('original cap exceeds plane tolerance')
        _one_patch(cap)
        shared=np.intersect1d(cap.ravel(),interface)
        if not set(shared)<=set(clamp):
            raise ValueError('cap intersects an unclamped solid interface; review or build rigid cuff')
        rim=np.isin(cap,interface).any(axis=1)
        if rim.any() and cap_policy=='strict':
            raise ValueError('native fixed pressure face contains fluid-solid shared nodes')
        core=cap[~rim]
        if not len(core):raise ValueError('no pressure-core triangles; refine or build reviewed rigid cuff')
        _one_patch(core)
        fraction=float(area[~rim].sum()/total)
        if fraction+1e-12<minimum_area_fraction:
            raise ValueError('pressure core area loss exceeds reviewed gate')
        rtag=None
        if rim.any():
            while next_tag in used:next_tag+=1
            if next_tag>2147483647:raise ValueError('rim tag range exhausted')
            rtag=next_tag;used.add(rtag);rim_tags.append(rtag)
            updated[ids[rim]]=rtag
            all_rim_nodes.update(map(int,np.unique(cap[rim])))
        core_faces.append(core)
        ca=float(area[~rim].sum());cc=np.sum(centers[~rim]*area[~rim,None],axis=0)/ca
        rows.append({'tag':tag,'rim_tag':rtag,'original_area_m2':total,'pressure_area_m2':ca,
                     'retained_area_fraction':fraction,'pressure_triangles':int(len(core)),
                     'clamped_annulus_triangles':int(rim.sum()),'shared_nodes_on_original_cap':int(len(shared)),
                     'pressure_center_lps_m':cc.tolist(),'outward_normal_lps':normal.tolist()})
    # Ports must not share nodes with one another: independent pressure patches.
    seen=set()
    for row,core in zip(rows,core_faces):
        ids=set(map(int,np.unique(core)))
        if seen&ids or ids&set(interface):raise ValueError('pressure cores share nodes or fluid-solid interface')
        seen|=ids
        free=ids-all_rim_nodes
        if not free:raise ValueError('all pressure core velocity nodes constrained by annulus')
        _,a,_=_face_geometry(p,core)
        # P1 integral weight associated with unconstrained normal-velocity nodes.
        weight=float(np.sum(a*np.isin(core,list(free)).sum(axis=1)/3))
        if weight<=0:raise ValueError('no free normal flux degrees of freedom')
        row.update({'free_velocity_nodes':len(free),'free_p1_area_weight_m2':weight,
                    'equivalent_circular_radius_m':float(np.sqrt(row['pressure_area_m2']/np.pi))})
    return updated,{'ports':rows,'rim_tags':rim_tags,'ordered_pressure_tags':pressure_tags,
                    'cap_policy':cap_policy,'geometry_unchanged':True,
                    'boundary_model_changed':bool(rim_tags),
                    'scope':'fixed pressure core and clamped annulus; not equivalent to original cap'}


def _load_source(directory):
    from eonmesh.bundle import check
    import meshio
    root=Path(directory)
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('unsafe source mesh bundle')
    quality=check(root)
    if quality.get('mode')!='fsi':raise ValueError('verified conforming FSI mesh required')
    fragment=_json(root/'eonsim.json'); d=fragment['fsi']['domains']
    if d.get('fluid_interface')!=3 or d.get('solid_interface')!=13 or d.get('fluid_constraints')!=[] or d.get('mesh_interface_overrides_constraints',False) or d.get('interface','matching')!='matching':
        raise ValueError('unsupported source interface or existing fluid boundary constraint')
    fm=meshio.read(root/'fluid.msh');sm=meshio.read(root/'solid.msh')
    def unpack(m):
        if [b.type for b in m.cells]!=['triangle','tetra']:raise ValueError('verified Tet4 mesh required')
        return m.cells[0].data,m.cell_data['gmsh:physical'][0]
    f,ft=unpack(fm);s,st=unpack(sm)
    interface=np.unique(f[ft==3]);si=np.unique(s[st==13])
    # EONMesh verified exact shared vertex coordinates and opposite faces.
    match={tuple(sm.points[i]):int(i) for i in si}
    if len(match)!=len(interface) or any(tuple(fm.points[i]) not in match for i in interface):
        raise ValueError('shared nodes differ from exact EONMesh correspondence')
    fixed={}
    for c in d['solid_constraints']:
        for node in np.unique(s[st==c['tag']]):
            fixed.setdefault(int(node),set()).update(c['components'])
    clamp=np.array([i for i in interface if fixed.get(match[tuple(fm.points[i])],set())=={0,1,2}],np.int64)
    reserved=set(map(int,st))|{int(d['fluid_region']),int(d['solid_region'])}
    return fm,sm,fragment,interface,clamp,reserved


def _case(fragment,plan,physics,solver):
    required={'dt','steps','density','viscosity','solid_density','young','poisson'}
    if not isinstance(physics,dict) or set(physics)!=required or any(type(physics[k]) not in (int,float) or not np.isfinite(physics[k]) or physics[k]<=0 for k in required-{'poisson','steps'}) or type(physics['steps'])!=int or not 1<=physics['steps']<=1000000 or not np.isfinite(physics['poisson']) or not -1<physics['poisson']<.5:
        raise ValueError('explicit valid synthetic or reviewed elastic physics required')
    if not isinstance(solver,dict) or set(solver)-{'relative_tolerance','absolute_tolerance','maximum_iterations','fields'} or not {'relative_tolerance','absolute_tolerance','maximum_iterations'}<=set(solver):
        raise ValueError('explicit native solver controls required')
    if not 0<solver['relative_tolerance']<1 or not 0<solver['absolute_tolerance'] or type(solver['maximum_iterations'])!=int or solver['maximum_iterations']<1 or not np.isfinite([solver['relative_tolerance'],solver['absolute_tolerance']]).all():
        raise ValueError('invalid native solver controls')
    if 'fields' in solver:
        if set(solver['fields'])!={'velocity','pressure','mesh','structure'} or any(set(x)!={'residual_scale'} or not np.isfinite(x['residual_scale']) or x['residual_scale']<=0 for x in solver['fields'].values()):
            raise ValueError('explicit four field residual scales required')
    cfg=copy.deepcopy(fragment);cfg['mesh']='fluid.msh';cfg['output']='solution.vtu'
    d=cfg['fsi']['domains'];d['solid_mesh']='solid.msh';d['pressure_tags']=plan['ordered_pressure_tags']
    d['fluid_constraints']=[{'tag':t,'components':[0,1,2]} for t in plan['rim_tags']]
    d['mesh_constraints']=[{'tag':t,'components':[0,1,2]} for t in plan['ordered_pressure_tags']+plan['rim_tags']]
    d['mesh_interface_overrides_constraints']=False
    cfg['fsi'].update(physics);cfg['fsi'].update({'pressure':0.,'output_interval':0,'pressure_face_history':False})
    cfg['time']={'scheme':'be'};cfg['time_control']={'max_retries':0};cfg['solver']=solver
    return cfg


def _derive(source,spec):
    if not isinstance(spec,dict) or set(spec)!={'reviewed','cap_policy','minimum_area_fraction','pressure_tags','physics','solver'}:
        raise ValueError('explicit fixed pressure port specification required')
    fm,sm,fragment,interface,clamp,reserved=_load_source(source)
    tags,plan=fixed_port_plan(fm.points,fm.cells[0].data,fm.cell_data['gmsh:physical'][0],interface,clamp,
          reserved_tags=reserved,**{k:spec[k] for k in ('reviewed','cap_policy','minimum_area_fraction','pressure_tags')})
    cfg=_case(fragment,plan,spec['physics'],spec['solver'])
    return fm,tags,plan,cfg


def prepare_external_fsi(source,spec,destination):
    import meshio
    fm,tags,plan,cfg=_derive(source,spec)
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.fixed-fsi-',dir=root.parent))
    try:
        field=copy.deepcopy(fm.field_data)
        for tag in plan['rim_tags']:field[f'clamped_annulus_{tag}']=np.array([tag,2])
        cell_data=copy.deepcopy(fm.cell_data)
        for key in ('gmsh:physical','gmsh:geometrical'):cell_data[key][0]=tags.copy()
        meshio.write(stage/'fluid.msh',meshio.Mesh(fm.points,fm.cells,cell_data=cell_data,field_data=field),file_format='gmsh22',binary=False)
        shutil.copyfile(Path(source)/'solid.msh',stage/'solid.msh')
        dump_json(stage/'case.yaml',cfg);dump_json(stage/'ports.json',plan);dump_json(stage/'reviewed-spec.json',spec)
        names={'fluid.msh','solid.msh','case.yaml','ports.json','reviewed-spec.json'}
        dump_json(stage/'manifest.json',{'schema':'eonmedimage.external-fixed-fsi','version':1,'state':'PREPARED_NOT_COUPLED',
             'source_bundle_sha256':digest(Path(source)/'manifest.json'),'source_fluid_sha256':digest(Path(source)/'fluid.msh'),
             'upstream':UPSTREAM,'files':{p:digest(stage/p) for p in sorted(names)}})
        verify_external_fsi(source,stage)
        if root.exists() or root.is_symlink():raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return root


def verify_external_fsi(source,directory):
    """Read back every triangle and cell and independently rederive all edits."""
    import meshio
    root=Path(directory);m=_json(root/'manifest.json')
    names={'fluid.msh','solid.msh','case.yaml','ports.json','reviewed-spec.json'}
    if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()) or set(p.name for p in root.iterdir())!=names|{'manifest.json'} or (m.get('schema'),m.get('version'),m.get('state'))!=('eonmedimage.external-fixed-fsi',1,'PREPARED_NOT_COUPLED') or m.get('upstream')!=UPSTREAM or set(m.get('files',{}))!=names:
        raise ValueError('invalid fixed-port case file set')
    if any(digest(root/p)!=sha for p,sha in m['files'].items()) or m['source_bundle_sha256']!=digest(Path(source)/'manifest.json') or m['source_fluid_sha256']!=digest(Path(source)/'fluid.msh') or digest(root/'solid.msh')!=digest(Path(source)/'solid.msh'):
        raise ValueError('fixed-port/source checksum mismatch')
    fm,tags,plan,cfg=_derive(source,_json(root/'reviewed-spec.json'))
    target=meshio.read(root/'fluid.msh')
    if [c.type for c in target.cells]!=['triangle','tetra'] or not np.array_equal(target.points,fm.points) or any(not np.array_equal(a.data,b.data) for a,b in zip(target.cells,fm.cells)):
        raise ValueError('derived mesh geometry/connectivity differs')
    for k in ('gmsh:physical','gmsh:geometrical'):
        if not np.array_equal(target.cell_data[k][0],tags) or not np.array_equal(target.cell_data[k][1],fm.cell_data[k][1]):
            raise ValueError('derived mesh labels differ from reviewed plan')
    if _json(root/'ports.json')!=plan or _json(root/'case.yaml')!=cfg:raise ValueError('derived native case semantics differ')
    return plan


def main(argv=None):
    p=argparse.ArgumentParser(prog='python -m eonmedimage.exchange.fixed_ports')
    s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('prepare');a.add_argument('source');a.add_argument('spec');a.add_argument('out')
    a=s.add_parser('check');a.add_argument('source');a.add_argument('directory')
    args=p.parse_args(argv)
    if args.command=='prepare':prepare_external_fsi(args.source,_json(args.spec),args.out)
    else:print(json.dumps(verify_external_fsi(args.source,args.directory),indent=2,allow_nan=False))
    return 0

if __name__=='__main__':raise SystemExit(main())
