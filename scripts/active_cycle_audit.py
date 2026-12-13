"""Independent complete-cycle audit for the native active full-cap BE ring.

Positive pressure/flow measurements and a completed period are not a
periodic-orbit certificate. Compare all captured phase-matched native state
channels and disclose nonconvergence. Do not infer actual patient physiology.
"""
import argparse
import json
import math
import re
from pathlib import Path
import numpy as np
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.ale_ports import verify_ale
from eonmedimage.exchange.native_cardio1d import verify_native
from eonmedimage.exchange.coupling_ledger import audit_ledger


def activation(t,period,onset,rise,fall):
    age=(t-onset)%period
    if age<rise:return .5*(1-math.cos(math.pi*age/rise))
    if age<rise+fall:return .5*(1+math.cos(math.pi*(age-rise)/fall))
    return 0.


def channel_floor(name):
    if name.startswith(('0d.p.','0d.ppc.','junction.p.')):return .01
    if name.startswith('0d.v.'):return 1e-11
    if name.startswith(('0d.q.','port.mean_q.')):return 1e-9
    if name.startswith('0d.motion.'):return 1e-6
    if name.startswith('1d.'):
        if '.area.' in name or '.history.' in name:return 1e-9
        if '.flow.' in name:return 1e-9
    if name.startswith('3d.rigid.'):return 1e-8
    m=re.fullmatch(r'3d\.node\.(\d+)\.(physical|solid_d)\.(\d+)',name)
    if m:
        k=int(m[3])
        if m[2]=='solid_d' and k<3:return 1e-8
        if m[2]=='physical':
            if k==3:return .01
            if 4<=k<=6:return 1e-8
            if k<3 or 7<=k<=9:return 1e-5
    raise ValueError('unknown physical state channel '+name)


def phase_comparison(values,names,phases,relative,stable_required):
    a=np.asarray(values,float)
    if a.ndim!=2 or a.shape[1]!=len(names) or not names or len(set(names))!=len(names) or type(phases)!=int or phases<2 or len(a)%phases or len(a)//phases<2 or not np.isfinite(a).all():
        raise ValueError('complete finite phase-matched native state matrix required')
    if not math.isfinite(relative) or relative<0 or type(stable_required)!=int or stable_required<1:raise ValueError('explicit periodic tolerance')
    floor=np.array([channel_floor(n) for n in names]);a=a.reshape(-1,phases,len(names))
    history=[];streak=0
    for k,(old,new) in enumerate(zip(a[:-1],a[1:]),2):
        error=np.abs(new-old)/(floor+relative*np.maximum(abs(old),abs(new)))
        j,i=np.unravel_index(np.argmax(error),error.shape);worst=float(error[j,i])
        streak=streak+1 if worst<=1. else 0
        history.append({'cycle':k,'max_scaled_error':worst,'worst_channel':names[i],
                        'phase_index':int(j)+1,'passed':worst<=1.})
    return {'converged':streak>=stable_required,'stable_comparisons':streak,'cycles':len(a),
            'phases_per_cycle':phases,'channels':len(names),'comparisons':history,
            'relative_tolerance':relative,'stable_comparisons_required':stable_required}


def expected_channels(native,global_nodes):
    """Build the independent expected schema from the verified input.
    This fixture is a single elastic chamber/ideal valve model; dynamic
    leaflet and viscoelastic state require a separately versioned observer.
    """
    if type(global_nodes)!=int or global_nodes<1:raise ValueError('invalid expected native node count')
    expected={f'3d.node.{gid}.physical.{k}' for gid in range(1,global_nodes+1) for k in range(10)}
    expected|={f'3d.node.{gid}.solid_d.{k}' for gid in range(1,global_nodes+1) for k in range(3)}
    expected|={f'0d.p.{i}' for i in range(5)}|{f'0d.v.{i}' for i in range(5)}|{f'0d.q.{i}' for i in range(4)}
    expected|={f'junction.p.{i}' for i in range(3)}|{f'port.mean_q.{i}' for i in range(6)}|{'3d.rigid.0','3d.rigid.1'}
    vessels=native['network']
    if len(vessels)!=1:raise ValueError('active fixture expects one native 1D branch')
    for v in vessels:
        label=v['label'];m=v['M']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',label) or type(m)!=int or m<=0 or v.get('viscoelastic') or v.get('phi_visco'):
            raise ValueError('unsupported active fixture native 1D observer')
        expected|={f'1d.{label}.{kind}.{i}' for kind in ('area','flow') for i in range(m)}
    return expected


def load_states(root,fixture,native,expected_global_nodes):
    paths=sorted(root.glob('state_rank*.jsonl'))
    if not paths:raise ValueError('missing native phase files')
    expected=fixture['cycles']*fixture['phases']
    names=[];blocks=[];ranks=set();global_nodes=None;owner={}
    for p in paths:
        rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        header=rows.pop(0)
        rank=header['rank'];count=header['ranks'];n=header['global_nodes'];channels=header['channels']
        if type(rank)!=int or type(count)!=int or type(n)!=int or n<1 or count!=len(paths) or not 0<=rank<count or rank in ranks or p.name!=f'state_rank{rank}.jsonl' or (global_nodes is not None and n!=global_nodes):
            raise ValueError('invalid distributed phase header')
        ranks.add(rank);global_nodes=n
        if not channels or len(channels)!=len(set(channels)) or set(channels)&set(names):raise ValueError('ambiguous phase channel identity')
        for c in channels:
            channel_floor(c)
            if c.startswith('3d.node.'):
                gid=int(c.split('.')[2])
                if gid in owner and owner[gid]!=rank:raise ValueError('duplicate global node owner')
                owner[gid]=rank
            elif rank!=0:raise ValueError('replicated non-node state')
        if len(rows)!=expected:raise ValueError('incomplete accepted phase count')
        for i,row in enumerate(rows,1):
            t=fixture['period_s']*(i/fixture['phases'])
            if row['phase_index']!=i or row['time_s']!=t or len(row['values'])!=len(channels):raise ValueError('misaligned accepted phase or channel count')
        blocks.append(np.array([r['values'] for r in rows],float));names+=channels
    if ranks!=set(range(len(paths))) or set(owner)!=set(range(1,global_nodes+1)):raise ValueError('incomplete owned-node coverage')
    if global_nodes!=expected_global_nodes or set(names)!=expected_channels(native,expected_global_nodes):
        raise ValueError('incomplete or extra native physical phase state compared with source mesh and 1D discretization')
    matrix=np.column_stack(blocks)
    if not np.isfinite(matrix).all():raise ValueError('nonfinite native phase state')
    return matrix,names,global_nodes


def audit(root,results,require_periodic=False):
    fixture=json.loads((root/'fixture.json').read_text())
    ref=verify_ale(root/'mesh',root/'ale');verify_native(root/'native')
    for k,p in [('native_fsi_manifest_sha256',root/'ale/manifest.json'),('native_1d_manifest_sha256',root/'native/manifest.json'),('crosswalk_sha256',root/'crosswalk.json')]:
        if fixture[k]!=digest(p):raise ValueError('reviewed active fixture checksum mismatch')
    # The native case horizon stays fixed. A verified journal can finish
    # early only at a complete converged beat, or at its declared budget.
    reviewed_max_cycles=fixture['cycles'];journal=None
    if (results/'journal-source.json').is_file():
        journal=json.loads((results/'journal-source.json').read_text())
        accepted=journal.get('accepted_cycles')
        if (journal.get('schema'),journal.get('version'),journal.get('fixture_sha256'),journal.get('reviewed_max_cycles'))!=('eonmedimage.assembled-active-cycle',1,digest(root/'fixture.json'),reviewed_max_cycles) or type(accepted)!=int or not 3<=accepted<=reviewed_max_cycles:
            raise ValueError('invalid assembled journal identity/cycle count')
        evidence={'ledger.jsonl','replay.ok',*(p.name for p in results.glob('state_rank*.jsonl'))}
        if set(journal['files'])!=evidence or any(digest(results/p)!=sha for p,sha in journal['files'].items()):
            raise ValueError('assembled journal evidence checksum mismatch')
        fixture={**fixture,'cycles':accepted}
    raw=[json.loads(l) for l in (results/'ledger.jsonl').read_text().splitlines() if l.strip()]
    n=fixture['cycles']*fixture['phases'];T=fixture['period_s'];phases=fixture['phases']
    if not raw or raw[0]['t0']!=0. or raw[-1]['t1']!=T*(n/phases):raise ValueError('incomplete active cycle horizon')
    r=audit_ledger(raw,domain_ports={'0D':[0,1],'1D':[0,1],'3D':[0,1]},junctions=fixture['junctions'],
           abs_volume_m3=5e-13,abs_pressure_pa=1e-8,abs_work_j=1e-12,storage_abs_m3=1e-11,storage_relative=.03)
    if not r['passed'] or r['max_errors']['global_drift_m3']>fixture['max_global_inventory_drift_m3']:raise ValueError('active closed inventory qualification failed')
    if not (results/'replay.ok').is_file():raise ValueError('missing phase-boundary restart evidence')
    areas={p['tag']:p['reference_area_m2'] for p in ref['ports']}
    max_area=max_flux=max_inv=0.;cycle_transport=[];phase=1;bins=np.zeros(6);previous_end=0.
    phase_means=[]
    for row in raw:
        if row['phase_index']!=phase or row['t0']!=previous_end:raise ValueError('unexpected accepted phase ledger ordering')
        previous_end=row['t1'];target=T*(phase/phases)
        if previous_end>target:raise ValueError('accepted phase overshoot')
        for j,d in enumerate(('0D','1D','3D')):
            for p in row['domains'][d]['ports']:bins[2*j+p['id']]+=p['inward_volume_m3']
        g=row['geometry']
        if not math.isfinite(g['independent_volume_m3']):raise ValueError('nonfinite independent fluid inventory')
        max_inv=max(max_inv,abs(g['independent_volume_m3']-row['domains']['3D']['volume_after_m3']))
        if {p['tag'] for p in g['ports']}!=set(areas):raise ValueError('missing cap geometry')
        for p in g['ports']:
            if not all(math.isfinite(p[k]) for k in ('area_m2','native_area_m2','independent_outward_flow_m3_s','native_outward_flow_m3_s','max_normal_displacement_m')) or p['area_m2']<=0:
                raise ValueError('nonfinite or nonpositive current cap geometry')
            if p['max_normal_displacement_m']!=0. or abs(p['area_m2']-p['native_area_m2'])>1e-13:raise ValueError('independent moving cap mismatch')
            max_area=max(max_area,abs(p['area_m2']/areas[p['tag']]-1))
            max_flux=max(max_flux,abs(p['independent_outward_flow_m3_s']-p['native_outward_flow_m3_s']))
        if previous_end==target:
            dt=target-T*((phase-1)/phases)
            phase_means.append(bins/dt);bins=np.zeros(6);phase+=1
    if phase!=n+1 or max_area<=1e-10 or max_flux>1e-12 or max_inv>1e-12:raise ValueError('incomplete phase integration or accepted-state geometry gate')
    # Independently derive the merged conforming node count from the original
    # verified EONMesh domains; the evidence header is not its own oracle.
    import meshio
    fm=meshio.read(root/'ale/fluid.msh');sm=meshio.read(root/'ale/solid.msh')
    ft=fm.get_cells_type('triangle');tags=fm.get_cell_data('gmsh:physical','triangle')
    shared=len(np.unique(ft[tags==3]))
    expected_nodes=len(fm.points)+len(sm.points)-shared
    native=json.loads((root/'native/cardio1d.yaml').read_text())
    state,names,nodes=load_states(results,fixture,native,expected_nodes)
    def channel(name):return state[:,names.index(name)]
    for j in range(6):
        if not np.allclose(channel(f'port.mean_q.{j}'),np.asarray(phase_means)[:,j],rtol=1e-10,atol=1e-14):
            raise ValueError('phase mean flux not reconstructed from raw windows')
    p=fixture['pump'];times=np.array([T*(i/phases) for i in range(1,n+1)])
    a=np.array([activation(t,T,p['onset_s'],p['rise_s'],p['fall_s']) for t in times])
    pressure=(1+p['active_to_passive_elastance_ratio']*a)*(channel('0d.v.2')-p['reference_volume_m3'])/p['compliance_m3_pa']
    law_error=float(np.max(abs(pressure-channel('0d.p.2'))))
    if law_error>1e-6 or np.max(a)<.99 or np.min(a)!=0.:raise ValueError('active native ventricular law or pulse not exercised')
    valve_reports={}
    for name,qname,up,down,rkey in (
        ('mitral','0d.q.2','0d.p.4','0d.p.2','mitral_resistance_pa_s_m3'),
        ('aortic','0d.q.3','0d.p.2','0d.p.3','aortic_resistance_pa_s_m3')):
        q=channel(qname);expected=np.maximum(channel(up)-channel(down),0.)/fixture[rkey]
        err=float(np.max(abs(q-expected)))
        if np.min(q)<-1e-13 or err>1e-10 or np.max(q)<=1e-12 or np.min(abs(q))>1e-12:
            raise ValueError('ideal valve law or open/closed phase not exercised: '+name)
        valve_reports[name]={'max_endpoint_law_error_m3_s':err,'max_forward_flow_m3_s':float(max(q)),
                             'open_phases':int(np.count_nonzero(q>1e-12)),
                             'closed_phases':int(np.count_nonzero(abs(q)<=1e-12))}
    for k in range(fixture['cycles']):
        rows=[x for x in raw if k*phases<x['phase_index']<=(k+1)*phases]
        vout=-math.fsum(x['domains']['0D']['ports'][0]['inward_volume_m3'] for x in rows)
        vin=math.fsum(x['domains']['0D']['ports'][1]['inward_volume_m3'] for x in rows)
        cycle_transport.append({'cycle':k+1,'arterial_net_m3':vout,'venous_net_m3':vin})
    if min(cycle_transport[-1]['arterial_net_m3'],cycle_transport[-1]['venous_net_m3'])<=1e-13:
        raise ValueError('no forward net closed circulation in last complete cycle')
    periodic=phase_comparison(state,names,phases,fixture['periodic_relative'],fixture['stable_comparisons_required'])
    if journal is not None:
        expected_state='PERIODIC_CONVERGED' if periodic['converged'] else 'BUDGET_EXHAUSTED_NOT_CONVERGED'
        if journal['assessment']['state']!=expected_state or journal['assessment']['periodic_qualification']!=periodic or (not periodic['converged'] and fixture['cycles']!=reviewed_max_cycles):
            raise ValueError('assembled prefix did not independently meet stopping criterion')
    result={'complete_active_cycle_passed':True,'periodic_qualification':periodic,
            'reviewed_max_cycles':reviewed_max_cycles,'accepted_complete_cycles':fixture['cycles'],
            'physical_scope':'low-pressure synthetic one-chamber circulation; no patient or temporal-order claim',
            'accepted_windows':len(raw),'rejected_attempts':sum(x['rejected'] for x in raw),
            'end_time_s':raw[-1]['t1'],'ledger':r,'owned_global_nodes':nodes,'cycle_transport':cycle_transport,
            'ventricular_law_max_error_pa':law_error,'ideal_valve_endpoint_checks':valve_reports,'max_fractional_cap_area_change':max_area,
            'max_independent_flux_error_m3_s':max_flux,'max_independent_inventory_error_m3':max_inv,
            'same_partition_active_restart':True,'fixture_sha256':digest(root/'fixture.json'),
            'raw_ledger_sha256':digest(results/'ledger.jsonl'),
            'phase_file_sha256':{p.name:digest(p) for p in sorted(results.glob('state_rank*.jsonl'))}}
    dump_json(results/'active-receipt.json',result);print(json.dumps(result,indent=2,allow_nan=False))
    if require_periodic and not periodic['converged']:raise SystemExit('full-state periodic gate not met within reviewed cycle budget')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fixture',type=Path);p.add_argument('results',type=Path);p.add_argument('--require-periodic',action='store_true');a=p.parse_args()
    audit(a.fixture.resolve(),a.results.resolve(),a.require_periodic)
