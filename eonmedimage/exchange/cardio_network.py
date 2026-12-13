"""Reviewed centreline tree to SI network and explicitly assumed 0D reductions."""
from collections import defaultdict
import numpy as np
from ..vascular.paths import VesselPath
from ..vascular.tree import Branch,validate_tree

_MMHG_PA=133.322387415


def tree_from_paths(paths,outlet_tags):
    """Split exact common prefixes of consistently oriented seeded paths.

    No geometric snapping, reversal, reconvergence, or unsupported loops.
    Input points/radii from a common seed-constrained image graph.
    """
    paths=list(paths); tags=list(outlet_tags)
    if len(paths)!=len(tags) or not paths or any(not isinstance(p,VesselPath) or p.radii is None for p in paths):
        raise ValueError('paths with radii and explicit terminal tags required')
    if len(set(tags))!=len(tags): raise ValueError('duplicate outlet tags')
    root=tuple(paths[0].points[0]); child=defaultdict(set); parent={}; radius={}; leaves={}
    for p,tag in zip(paths,tags):
        keys=[tuple(x) for x in p.points]
        if keys[0]!=root or len(set(keys))!=len(keys): raise ValueError('common root and simple paths required')
        for k,r in zip(keys,p.radii):
            if k in radius and not np.isclose(radius[k],r,rtol=1e-6,atol=1e-9): raise ValueError('inconsistent shared radius')
            radius[k]=float(r)
        for a,b in zip(keys,keys[1:]):
            if b in parent and parent[b]!=a: raise ValueError('paths reconverge; unsupported non-tree network')
            parent[b]=a; child[a].add(b)
        if keys[-1] in leaves: raise ValueError('duplicate target')
        leaves[keys[-1]]=tag
    if root in parent or len(child[root])!=1 or any(child[k] for k in leaves): raise ValueError('tree needs a shared root segment and terminal-only targets')
    branches=[]
    def visit(start,next_node,parent_id):
        seq=[start,next_node]
        while len(child[seq[-1]])==1: seq.append(next(iter(child[seq[-1]])))
        end=seq[-1]; bid=f'b{len(branches)+1:04d}'
        if not child[end] and end not in leaves: raise ValueError('unlabelled terminal')
        branches.append(Branch(bid,VesselPath(seq,[radius[k] for k in seq]),parent_id,'',leaves.get(end)))
        for n in sorted(child[end]): visit(end,n,bid)
    visit(root,next(iter(child[root])),None)
    validate_tree(branches,junction_tolerance_mm=0.)
    return branches


def network_si(branches,*,density,viscosity,wall):
    """Compute geometry, viscous R, inertance and thin-ring C estimates.

    Explicit per-branch modulus and thickness, or a reviewed constant wall
    assumption. No RCR identification or compliance inference from CTA alone.
    """
    branches=list(branches); topo=validate_tree(branches,junction_tolerance_mm=1e-6)
    if not np.isfinite([density,viscosity]).all() or density<=0 or viscosity<=0: raise ValueError('explicit positive fluid properties')
    if not isinstance(wall,dict) or set(wall)!=set(b.id for b in branches): raise ValueError('one reviewed wall specification per branch')
    result=[]
    for b in branches:
        p=b.path; s=p.arc_length*1e-3
        if p.radii is None: raise ValueError('radius samples required')
        r=p.radii*1e-3
        w=wall[b.id]
        if set(w)!={'young_pa','thickness_mm','source'} or w['source'] not in ('user_assumption','image_derived_estimate'):
            raise ValueError('explicit wall provenance required')
        E=float(w['young_pa']); h=np.asarray(w['thickness_mm'],float)*1e-3
        if h.ndim==0: h=np.full(r.shape,float(h))
        if h.shape!=r.shape or not np.isfinite(h).all() or np.any(h<=0) or not np.isfinite(E) or E<=0:
            raise ValueError('positive aligned wall values required')
        # trapezoid on the physical centerline, compatible with NumPy 1.x.
        def integral(v): return float(np.sum(np.diff(s)*(v[:-1]+v[1:])/2))
        A=np.pi*r*r
        R=integral(8*viscosity/(np.pi*r**4))
        L=integral(density/A)
        C=integral(2*np.pi*r**3/(E*h))
        speed=np.sqrt(E*h/(2*density*r))
        result.append({'id':b.id,'parent':b.parent,'from_node':'inlet' if b.parent is None else b.parent+'_end',
                       'to_node':b.id+'_end','outlet_tag':b.outlet_tag,'points_m':(p.points*1e-3).tolist(),
                       's_m':s.tolist(),'area_m2':A.tolist(),'radius_m':r.tolist(),'wall_thickness_m':h.tolist(),
                       'young_pa':E,'wall_source':w['source'],'thin_wall_ratio_max':float(max(h/r)),
                       'thin_wall_applicability_warning':bool(np.any(h/r>.1)),
                       'length_m':float(s[-1]),'volume_m3':integral(A),
                       'R_pa_s_m3':R,'L_pa_s2_m3':L,'C_m3_pa':C,'wave_speed_m_s':speed.tolist()})
    return {'schema':'eonmedimage.cardio-network','version':1,'units':'SI','coordinate_system':'LPS',
            'root':topo['root'],'density_kg_m3':density,'viscosity_pa_s':viscosity,'branches':result,
            'constitutive_assumptions':'circular locally fully-developed Poiseuille; rigid-fluid inertance; thin linear elastic ring',
            'eoncardio1d_native_import_qualified':False}


def native_0d_resistive(network,*,inlet_pressure_pa,terminal_loads,hr=60):
    """Actual EONCardio0D steady R network, all native units mmHg/mL/s.

    Terminal loads and pressures are explicit; computed R/L/C estimates remain
    in the neutral network, not silently substituted as calibrated RCR.
    """
    if network.get('schema')!='eonmedimage.cardio-network' or not np.isfinite([inlet_pressure_pa,hr]).all() or hr<=0:
        raise ValueError('valid neutral network and pressure/heart rate required')
    branches=network['branches']; leaves={str(b['outlet_tag']) for b in branches if b['outlet_tag'] is not None}
    if set(terminal_loads)!=leaves: raise ValueError('one explicitly reviewed terminal load per outlet')
    modules=[{'type':'Pressure','name':'inlet','P':float(inlet_pressure_pa/_MMHG_PA)}]
    for b in branches:
        modules.append({'type':'Junction','name':b['to_node']})
        modules.append({'type':'R','name':b['id'],'from':b['from_node'],'to':b['to_node'],'R':b['R_pa_s_m3']*1e-6/_MMHG_PA})
        if b['outlet_tag'] is not None:
            load=terminal_loads[str(b['outlet_tag'])]
            if set(load)!={'R_pa_s_m3','distal_pressure_pa'} or not np.isfinite(list(load.values())).all() or load['R_pa_s_m3']<=0:
                raise ValueError('explicit positive terminal resistance and distal pressure required')
            dst=b['id']+'_distal'
            modules.extend([{'type':'Pressure','name':dst,'P':load['distal_pressure_pa']/_MMHG_PA},
                {'type':'R','name':b['id']+'_terminal','from':b['to_node'],'to':dst,'R':load['R_pa_s_m3']*1e-6/_MMHG_PA}])
    return {'title':'EONMedImage geometry-derived steady resistance research network','hr':hr,'integrator':'backward_euler',
            'steps_per_cycle':20,'max_cycles':10,'tol':1e-9,'modules':modules}
