"""Reviewed multi-component dissection graph without guessing tear resistance."""
import numpy as np
from scipy import ndimage as ndi

def dissection_graph(anatomy,tear_resistances,*,reviewed):
    if reviewed is not True or set(tear_resistances)!={t.name for t in anatomy.tears}:
        raise ValueError('one reviewed resistance per explicit tear required')
    st=ndi.generate_binary_structure(3,1)
    fl,n=ndi.label(anatomy.false_lumen.data,st)
    volume=float(np.prod(anatomy.true_lumen.spatial.spacing))*1e-9
    nodes=[{'id':'TL','volume_m3':float(anatomy.true_lumen.data.sum()*volume)}]
    nodes.extend({'id':f'FL{i}','volume_m3':float((fl==i).sum()*volume)} for i in range(1,n+1))
    edges=[]
    for t in anatomy.tears:
        adjacent=set(fl[ndi.binary_dilation(t.mask.data,st)])-{0}
        if len(adjacent)!=1: raise ValueError('tear connects ambiguous false lumen components: '+t.name)
        resistance=tear_resistances[t.name]
        if type(resistance) not in (int,float) or not np.isfinite(resistance) or resistance<=0: raise ValueError('explicit positive tear resistance')
        edges.append({'id':t.name,'from':'TL','to':f'FL{next(iter(adjacent))}','R_pa_s_m3':float(resistance)})
    connected={x['to'] for x in edges}
    return {'schema':'eonmedimage.dissection-component-graph','version':1,'units':'SI',
            'nodes':nodes,'tears':edges,'isolated_components':[x['id'] for x in nodes if x['id']!='TL' and x['id'] not in connected],
            'scope':'reviewed component graph, parallel tears preserved; not axial 1D or calibrated dissection dynamics'}
