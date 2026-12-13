"""Independent six-rigid-mode projection of the accepted native solid state.

The fit is unweighted over reference solid nodes, not mass weighted. It is a
diagnostic of small rotation and translation components, not a finite-rotation
constitutive model. The original convergence metric is not changed.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.ale_ports import verify_ale
from active_cycle_audit import load_states


def rigid_projection(points,displacements):
    x=np.asarray(points,float);u=np.asarray(displacements,float)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)<4 or u.ndim<2 or u.shape[-2:]!=x.shape or not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError('finite reference points and complete displacement states required')
    q=x-x.mean(axis=0);L=np.linalg.norm(q,axis=1).max()
    if L<=0:raise ValueError('degenerate reference solid points')
    G=np.zeros((len(x),3,6))
    G[:,:,:3]=np.eye(3)
    for i,axis in enumerate(np.eye(3)):G[:,:,3+i]=np.cross(axis,q)/L
    A=G.reshape(-1,6)
    flat=u.reshape(-1,3*len(x))
    coef,_,rank,_=np.linalg.lstsq(A,flat.T,rcond=None)
    if rank!=6:raise ValueError('rank-deficient rigid mode basis')
    coef=coef.T;fit=coef@A.T;res=flat-fit
    norm=np.linalg.norm(flat,axis=1)
    fraction=np.divide(np.linalg.norm(fit,axis=1),norm,out=np.zeros_like(norm),where=norm>0)
    lead=u.shape[:-2]
    return {'translation_m':coef[:,:3].reshape(*lead,3),
            'rotation_rad':(coef[:,3:]/L).reshape(*lead,3),
            'nonrigid_rms_m':np.sqrt(np.mean(res**2,axis=1)).reshape(lead),
            'rigid_norm_fraction':fraction.reshape(lead)}


def joined_reference(root):
    # The pinned native reader retains fluid-node ordering, maps conforming
    # interface vertices by coordinate, then appends unmatched solid nodes.
    import meshio
    f=meshio.read(root/'ale/fluid.msh');s=meshio.read(root/'ale/solid.msh')
    fp=f.points;sp=s.points
    ff=f.get_cells_type('triangle');ft=f.get_cell_data('gmsh:physical','triangle')
    sf=s.get_cells_type('triangle');st=s.get_cell_data('gmsh:physical','triangle')
    fi=np.unique(ff[ft==3]);si=np.unique(sf[st==13])
    exact={tuple(fp[i]):int(i) for i in fi}
    if len(exact)!=len(fi) or len(fi)!=len(si):raise ValueError('invalid conforming interface')
    mapping={int(i):exact[tuple(sp[i])] for i in si}
    if len(set(mapping.values()))!=len(fi):raise ValueError('non-bijective shared reference nodes')
    joined=list(fp)
    for i,p in enumerate(sp):
        if i not in mapping:mapping[i]=len(joined);joined.append(p)
    ids=np.array([mapping[i] for i in range(len(sp))],int)
    return np.asarray(joined,float),ids


def audit(root,results,require=False):
    verify_ale(root/'mesh',root/'ale')
    f=json.loads((root/'fixture.json').read_text())
    receipt=json.loads((results/'active-receipt.json').read_text())
    if receipt['fixture_sha256']!=digest(root/'fixture.json') or receipt['raw_ledger_sha256']!=digest(results/'ledger.jsonl'):
        raise ValueError('active receipt source mismatch')
    actual=receipt['accepted_complete_cycles']
    if type(actual)!=int or not 3<=actual<=f['cycles']:raise ValueError('invalid accepted cycle count')
    f={**f,'cycles':actual};P=f['phases']
    if any(digest(results/p)!=sha for p,sha in receipt['phase_file_sha256'].items()):
        raise ValueError('active state checksum mismatch')
    points,solid_ids=joined_reference(root)
    state,names,_=load_states(results,f,json.loads((root/'native/cardio1d.yaml').read_text()),len(points))
    idx={x:i for i,x in enumerate(names)}
    d=state[:,[idx[f'3d.node.{i+1}.solid_d.{k}'] for i in solid_ids for k in range(3)]].reshape(len(state),len(solid_ids),3)
    fit=rigid_projection(points[solid_ids],d)
    angle=fit['rotation_rad'][:,0]
    rows=[]
    for k in range(actual):
        i=(k+1)*P-1;section=slice(k*P,(k+1)*P)
        rows.append({'cycle':k+1,'axial_rotation_end_rad':float(angle[i]),
            'max_abs_axial_rotation_rad':float(np.max(abs(angle[section]))),
            'translation_end_m':fit['translation_m'][i].tolist(),
            'rotation_end_rad':fit['rotation_rad'][i].tolist(),
            'nonrigid_rms_end_m':float(fit['nonrigid_rms_m'][i]),
            'rigid_norm_fraction_end':float(fit['rigid_norm_fraction'][i])})
    support=f.get('circumferential_support')
    limit=support['max_abs_axial_rotation_rad'] if support else None
    if support and (support.get('reviewed') is not True or not math.isfinite(limit) or limit<=0):
        raise ValueError('invalid reviewed circumferential gate')
    peak=float(np.max(abs(angle)))
    converged=receipt['periodic_qualification']['converged']
    out={'schema':'eonmedimage.active-torsion-diagnostic','version':1,'source_fixture_sha256':digest(root/'fixture.json'),
        'active_receipt_sha256':digest(results/'active-receipt.json'),'solid_reference_nodes':len(solid_ids),
        'fit':'unweighted six infinitesimal rigid modes on exact joined reference coordinates',
        'max_abs_axial_rotation_rad':peak,'reviewed_rotation_limit_rad':limit,
        'rotation_gate_passed':None if limit is None else peak<=limit,
        'full_state_periodic_converged':converged,'cycles':rows,
        'passed':bool(support and peak<=limit and converged),
        'scope':'changed synthetic circumferential support, not a correction of the unsupported model or physiological validation'}
    dump_json(results/'torsion-receipt.json',out);print(json.dumps(out,indent=2,allow_nan=False))
    if require and not out['passed']:raise SystemExit('circumferential stability or full-state periodic gate not met')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fixture',type=Path);p.add_argument('results',type=Path)
    p.add_argument('--require-stable',action='store_true');a=p.parse_args()
    audit(a.fixture.resolve(),a.results.resolve(),a.require_stable)
