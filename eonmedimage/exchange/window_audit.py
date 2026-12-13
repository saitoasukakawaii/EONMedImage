"""Independent paired-window pressure, integrated volume and work checks.

Work must be integrated by each backend; never multiply separately averaged
pressure and flow for a time-varying interface. 0D inward and 1D outward are
converted to a common outward convention at the audit boundary.
"""
import csv
import json
from pathlib import Path
import numpy as np


def audit_windows(records,*,port_ids,abs_volume_m3,abs_pressure_pa,abs_work_j,
                  relative_volume=1e-8,relative_pressure=1e-8,relative_work=1e-8,
                  global_volume_tol_m3=1e-12):
    if not isinstance(port_ids,list) or not port_ids or len(set(port_ids))!=len(port_ids) or any(type(i)!=int or i<1 for i in port_ids):
        raise ValueError('unique explicit native port IDs required')
    tols=[abs_volume_m3,abs_pressure_pa,abs_work_j,relative_volume,relative_pressure,relative_work,global_volume_tol_m3]
    if not np.isfinite(tols).all() or min(tols)<0 or global_volume_tol_m3<=0: raise ValueError('valid independent tolerances required')
    if not records: raise ValueError('nonempty accepted records required')
    start=None; prev=None; cumulative=0.; worst={'volume_m3':0.,'pressure_pa':0.,'work_j':0.,'storage_m3':0.,'global_drift_m3':0.}
    failures=[]
    for k,r in enumerate(records):
        t0,t1=float(r['t0']),float(r['t1'])
        if not np.isfinite([t0,t1]).all() or t1<=t0 or (prev is not None and abs(t0-prev)>1e-12):
            raise ValueError('noncontiguous accepted time windows')
        prev=t1
        a0,a1,b0,b1=(float(r[x]) for x in ('v1_before','v1_after','v0_before','v0_after'))
        if not np.isfinite([a0,a1,b0,b1]).all() or min(a0,a1,b0,b1)<0: raise ValueError('invalid accepted storage')
        if start is None: start=a0+b0
        if k and max(abs(a0-prev_a),abs(b0-prev_b))>global_volume_tol_m3: failures.append({'window':k+1,'kind':'domain storage continuity'})
        prev_a,prev_b=a1,b1
        entries=r['ports']
        if len(entries)!=len(port_ids) or {p['id'] for p in entries}!=set(port_ids):
            raise ValueError('missing or duplicate port exchange')
        one=zero=0.
        for p in entries:
            v1,v0,p1,p0,w1,w0=(float(p[x]) for x in ('v1_out','v0_in','p1_pa','p0_pa','w1_out','w0_in'))
            if not np.isfinite([v1,v0,p1,p0,w1,w0]).all(): raise ValueError('nonfinite exchange')
            one+=v1;zero+=v0
            for kind,x,y,floor,relative in [('volume_m3',v1,v0,abs_volume_m3,relative_volume),
                       ('pressure_pa',p1,p0,abs_pressure_pa,relative_pressure),('work_j',w1,w0,abs_work_j,relative_work)]:
                error=abs(x-y); worst[kind]=max(worst[kind],error)
                if error>floor+relative*max(abs(x),abs(y)):
                    failures.append({'window':k+1,'port':p['id'],'kind':kind})
        local=max(abs(a1-a0+one),abs(b1-b0-zero))
        drift=abs(a1+b1-start); worst['storage_m3']=max(worst['storage_m3'],local); worst['global_drift_m3']=max(worst['global_drift_m3'],drift)
        cumulative+=one-zero
        if local>global_volume_tol_m3 or drift>global_volume_tol_m3: failures.append({'window':k+1,'kind':'domain/global storage'})
    return {'windows':len(records),'end_time_s':prev,'max_errors':worst,'cumulative_exchange_residual_m3':cumulative,
            'failures':failures,'passed':not failures,'scope':'accepted native window balance; not discretization or clinical validation'}


def periodic_gate(cycles,channel_floors,*,tolerance,required_stable=2):
    """Phase-matched waveform metric for fully sampled accepted cycles."""
    a=np.asarray(cycles,float); floors=np.asarray(channel_floors,float)
    if a.ndim!=3 or a.shape[0]<2 or a.shape[1]<2 or floors.shape!=(a.shape[2],) or not np.isfinite(a).all() or not np.isfinite(floors).all() or np.any(floors<=0) or not np.isfinite(tolerance) or tolerance<=0 or type(required_stable)!=int or required_stable<1:
        raise ValueError('phase-aligned cycles and positive channel-specific floors required')
    history=[]; streak=0
    for old,new in zip(a[:-1],a[1:]):
        scale=np.maximum(floors,np.maximum(np.max(abs(old),axis=0),np.max(abs(new),axis=0)))
        error=np.max(abs(new-old),axis=0)/scale
        value=float(max(error)); history.append({'error':value,'worst_channel':int(np.argmax(error))})
        streak=streak+1 if value<=tolerance else 0
    return {'cycles':len(a),'comparisons':history,'stable_cycles':streak,'converged':streak>=required_stable}


def read_native_csv(path):
    groups={}
    with Path(path).open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            k=int(row['window'])
            if k<1: raise ValueError('invalid window number')
            values={x:float(row[x]) for x in ('t0','t1','v1_before','v1_after','v0_before','v0_after')}
            g=groups.setdefault(k,{**values,'ports':[]})
            if any(g[x]!=v for x,v in values.items()): raise ValueError('inconsistent duplicated window state')
            g['ports'].append({'id':int(row['node']),**{x:float(row[x]) for x in ('v1_out','v0_in','p1_pa','p0_pa','w1_out','w0_in')}})
    if sorted(groups)!=list(range(1,len(groups)+1)): raise ValueError('missing accepted windows')
    return [groups[k] for k in sorted(groups)]
