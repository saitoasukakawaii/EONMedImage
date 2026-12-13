"""Explicit vessel tree. Anatomic topology is never guessed from diameter."""
from dataclasses import dataclass
import numpy as np
from .paths import VesselPath


@dataclass(frozen=True)
class Branch:
    id: str
    path: VesselPath
    parent: str | None = None
    name: str = ''
    outlet_tag: int | None = None


def validate_tree(branches, junction_tolerance_mm=1.):
    if not np.isfinite(junction_tolerance_mm) or junction_tolerance_mm<0: raise ValueError('invalid junction tolerance')
    branches=list(branches); by_id={b.id:b for b in branches}
    if not branches or len(by_id)!=len(branches) or any(not isinstance(b.id,str) or not b.id or not isinstance(b.path,VesselPath) for b in branches): raise ValueError('unique branch IDs and paths required')
    roots=[b for b in branches if b.parent is None]
    if len(roots)!=1: raise ValueError('exactly one root required')
    tags=[]
    parents={b.parent for b in branches if b.parent is not None}
    for b in branches:
        seen={b.id}; cursor=b
        while cursor.parent is not None:
            if cursor.parent not in by_id or cursor.parent in seen: raise ValueError('cycle or missing parent')
            seen.add(cursor.parent); cursor=by_id[cursor.parent]
        if b.parent is not None:
            gap=np.linalg.norm(b.path.points[0]-by_id[b.parent].path.points[-1])
            if gap>junction_tolerance_mm: raise ValueError('branch junction gap exceeds tolerance')
        if b.id in parents and b.outlet_tag is not None: raise ValueError('internal branches cannot carry outlet tags')
        if b.id not in parents:
            tag=b.outlet_tag
            if type(tag)!=int or not (tag==2 or 100<=tag<=2147483647): raise ValueError('leaf requires explicit outlet tag')
            tags.append(tag)
    if len(tags)!=len(set(tags)): raise ValueError('duplicate outlet tags')
    return {'root':roots[0].id,'branches':[{'id':b.id,'name':b.name,'parent':b.parent,'outlet_tag':b.outlet_tag,'length_mm':float(b.path.arc_length[-1])} for b in branches]}


def morphology(path):
    s=path.arc_length; p=path.points
    result={'length_mm':float(s[-1])}
    if path.radii is not None:
        result['radius_mm']=path.radii.tolist(); result['diameter_mm']=(2*path.radii).tolist()
        result['radius_derived_area_mm2']=(np.pi*path.radii**2).tolist()
        result['radius_gradient']=np.gradient(path.radii,s).tolist()
    if len(s)>=3:
        v=np.gradient(p,s,axis=0,edge_order=2); a=np.gradient(v,s,axis=0,edge_order=2)
        speed=np.linalg.norm(v,axis=1)
        if (speed<=1e-10).any(): raise ValueError('singular discrete path tangent')
        result['curvature_per_mm']=(np.linalg.norm(np.cross(v,a),axis=1)/speed**3).tolist()
    return result
