"""Independent multidomain accepted-window audit in SI, with inward sign.

No endpoint flow substituted for stage-integrated volume. Static pressure
work is reported separately from full mechanical energy.
"""
import math
import numpy as np


def audit_ledger(records,*,domain_ports,junctions,abs_volume_m3,abs_pressure_pa,
                 abs_work_j,relative=1e-8,storage_abs_m3=1e-12,storage_relative=.03):
    if not isinstance(domain_ports,dict) or len(domain_ports)<2 or any(not isinstance(k,str) or not k or not isinstance(v,list) or not v or any(type(i)!=int or i<0 for i in v) or len(set(v))!=len(v) for k,v in domain_ports.items()):
        raise ValueError('explicit domain port identities required')
    ids={(k,i) for k,v in domain_ports.items() for i in v}
    assigned=set();groups=[]
    for j in junctions:
        if not isinstance(j,list) or len(j)<2 or any(not isinstance(x,list) or len(x)!=2 for x in j):
            raise ValueError('explicit cross-domain junction required')
        keys=[tuple(x) for x in j]
        if len(set(keys))!=len(keys) or any(x not in ids or x in assigned for x in keys) or len({k[0] for k in keys})<2:
            raise ValueError('ambiguous or duplicate junction binding')
        assigned.update(keys);groups.append(keys)
    if assigned!=ids:raise ValueError('unbound native port')
    tol=[abs_volume_m3,abs_pressure_pa,abs_work_j,relative,storage_abs_m3,storage_relative]
    if not np.isfinite(tol).all() or min(tol)<0 or storage_abs_m3<=0 or not records:raise ValueError('valid audit tolerances and evidence required')
    worst={'junction_volume_m3':0.,'junction_pressure_pa':0.,'junction_work_j':0.,
           'storage_residual_m3':0.,'global_drift_m3':0.}
    failures=[];previous=None;initial=None;prior=None
    accumulated_storage_bound=0.
    for k,row in enumerate(records,1):
        t0=float(row['t0']);t1=float(row['t1']);d=row['domains']
        if not np.isfinite([t0,t1]).all() or t1<=t0 or previous is not None and abs(previous-t0)>1e-12 or set(d)!=set(domain_ports):
            raise ValueError('noncontiguous accepted time/domain records')
        previous=t1;port={};begin=[];end=[];window_bound=0.
        next_storage={}
        for name in domain_ports:
            x=d[name];a=float(x['volume_before_m3']);b=float(x['volume_after_m3'])
            if not np.isfinite([a,b]).all() or min(a,b)<=0:raise ValueError('positive finite domain inventories required')
            if prior is not None and abs(a-prior[name])>storage_abs_m3:
                failures.append({'window':k,'domain':name,'kind':'inventory continuity'})
            next_storage[name]=b;begin.append(a);end.append(b)
            entries=x['ports']
            if len(entries)!=len(domain_ports[name]) or {e['id'] for e in entries}!=set(domain_ports[name]):
                raise ValueError('missing or duplicate native exchange record')
            for e in entries:
                v,p,w=(float(e[key]) for key in ('inward_volume_m3','pressure_pa','inward_work_j'))
                if not np.isfinite([v,p,w]).all():raise ValueError('nonfinite exchange')
                port[name,e['id']]=(v,p,w)
                if abs(w-p*v)>abs_work_j+relative*max(abs(w),abs(p*v)):
                    failures.append({'window':k,'domain':name,'port':e['id'],'kind':'held pressure work'})
            vs=[port[name,i][0] for i in domain_ports[name]]
            err=abs(b-a-math.fsum(vs));bound=storage_abs_m3+storage_relative*math.fsum(abs(v) for v in vs)
            worst['storage_residual_m3']=max(worst['storage_residual_m3'],err);window_bound+=bound
            if err>bound:failures.append({'window':k,'domain':name,'kind':'domain storage'})
        if initial is None:initial=math.fsum(begin)
        prior=next_storage
        for j,group in enumerate(groups,1):
            v,p,w=zip(*(port[x] for x in group))
            er=[abs(math.fsum(v)),max(p)-min(p),abs(math.fsum(w))]
            bounds=[abs_volume_m3+relative*math.fsum(abs(z) for z in v),
                    abs_pressure_pa+relative*max(abs(z) for z in p),
                    abs_work_j+relative*math.fsum(abs(z) for z in w)]
            for field,e,b in zip(('junction_volume_m3','junction_pressure_pa','junction_work_j'),er,bounds):
                worst[field]=max(worst[field],e)
                if e>b:failures.append({'window':k,'junction':j,'kind':field})
            window_bound+=bounds[0]
        accumulated_storage_bound+=window_bound
        drift=abs(math.fsum(end)-initial);worst['global_drift_m3']=max(worst['global_drift_m3'],drift)
        if drift>accumulated_storage_bound:failures.append({'window':k,'kind':'global inventory'})
    return {'windows':len(records),'end_time_s':previous,'max_errors':worst,
            'accumulated_global_bound_m3':accumulated_storage_bound,'failures':failures,'passed':not failures,
            'scope':'closed held-pressure exchange ledger; separate secant inventory error, not total energy or physiological convergence'}
