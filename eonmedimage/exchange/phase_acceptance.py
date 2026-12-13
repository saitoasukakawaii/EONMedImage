"""Phase-aligned acceptance for complete periodic state observations.

No resampling or interpolation of missing accepted phases. A small
pressure-only or outlet-flow-only comparison is not full-state convergence.
"""
import math
import numpy as np
from .window_audit import periodic_gate


def assess_cycles(samples,*,period_s,phase_count,start_s,channel_floors,
                  tolerance,required_stable=2,required_channels=None):
    if type(phase_count)!=int or phase_count<2 or not math.isfinite(period_s) or period_s<=0 or not math.isfinite(start_s) or not isinstance(channel_floors,dict) or not channel_floors:
        raise ValueError('explicit complete phase grid and named channel floors required')
    channels=sorted(channel_floors)
    if required_channels is not None and (not isinstance(required_channels,list) or len(set(required_channels))!=len(required_channels) or set(required_channels)!=set(channels)):
        raise ValueError('missing required state channels')
    if not samples or len(samples)%phase_count or len(samples)//phase_count<2:
        raise ValueError('at least two complete accepted cycles required')
    values=[]
    for i,row in enumerate(samples,1):
        if set(row)!={'time_s','accepted','channels'} or row['accepted'] is not True or set(row['channels'])!=set(channels):
            raise ValueError('accepted samples and identical complete channel sets required')
        target=start_s+period_s*i/phase_count
        if not math.isfinite(row['time_s']) or not math.isclose(row['time_s'],target,rel_tol=0,abs_tol=8*np.finfo(float).eps*max(abs(target),period_s)):
            raise ValueError('missing or misaligned accepted phase')
        values.append([row['channels'][k] for k in channels])
    array=np.asarray(values,float).reshape(-1,phase_count,len(channels))
    result=periodic_gate(array,[channel_floors[k] for k in channels],tolerance=tolerance,required_stable=required_stable)
    result['channels']=channels
    for r in result['comparisons']:r['worst_channel_name']=channels[r['worst_channel']]
    result.update({'phase_count':phase_count,'period_s':period_s,'full_required_state_observed':required_channels is not None,
                   'scope':'phase-matched accepted supplied channels only; not a patient or full-field native run unless all required state channels supplied'})
    return result
