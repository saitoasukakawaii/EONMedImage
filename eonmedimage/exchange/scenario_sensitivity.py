"""Deterministic geometry/material scenarios, not calibrated probabilities."""
import copy
import numpy as np
from .cardio_network import network_si
from ..vascular.paths import VesselPath
from ..vascular.tree import Branch


def evaluate_scenarios(network,scenarios,*,reviewed):
    if reviewed is not True or network.get('schema')!='eonmedimage.cardio-network' or not isinstance(scenarios,list) or not scenarios:
        raise ValueError('reviewed explicit geometry scenarios required')
    result=[]; names=set()
    for scenario in scenarios:
        if set(scenario)!={'id','radius_factor','thickness_factor','young_factor'} or not isinstance(scenario['id'],str) or not scenario['id'] or scenario['id'] in names:
            raise ValueError('unique scenario IDs and explicit factors required')
        names.add(scenario['id'])
        factors=[scenario[k] for k in ('radius_factor','thickness_factor','young_factor')]
        if any(type(x) not in (float,int) or not np.isfinite(x) or x<=0 for x in factors):
            raise ValueError('positive finite scenario factors required')
        rf,hf,ef=factors; bs=[]; wall={}
        for b in network['branches']:
            path=VesselPath(np.array(b['points_m'])*1000,np.array(b['radius_m'])*1000*rf)
            bs.append(Branch(b['id'],path,b['parent'],'',b['outlet_tag']))
            wall[b['id']]={'young_pa':b['young_pa']*ef,'thickness_mm':(np.array(b['wall_thickness_m'])*1000*hf).tolist(),'source':'user_assumption'}
        out=network_si(bs,density=network['density_kg_m3'],viscosity=network['viscosity_pa_s'],wall=wall)
        result.append({'id':scenario['id'],'factors':scenario,'branches':out['branches']})
    return {'schema':'eonmedimage.network-sensitivity','version':1,'scenarios':result,
            'scope':'explicit deterministic radius/thickness/modulus perturbations; not patient probability or physiological calibration'}
