"""Versioned, checksum-verified medical geometry export aligned with EONMesh v1."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
import shutil
import numpy as np
from .. import __version__


def dump_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')


def digest(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def opening_center(points):
    """Use EONMesh's welded vertex order even for nearly tied centroids."""
    return points[np.lexsort((points[:,2],points[:,1],points[:,0]))].mean(axis=0)


def port_geometry(surface):
    """Match EONMesh's lexicographic opening IDs and strict relative planarity."""
    out=[]
    for i,loop in enumerate(surface.boundary_loops(),1):
        p=surface.points[loop]; center=opening_center(p)
        scale=np.linalg.norm(np.ptp(p,axis=0)); u,s,v=np.linalg.svd((p-center)/scale,full_matrices=False)
        error=float(np.abs((p-center)@v[2]).max()); uv=(p-center)@v[:2].T
        from ..vascular.contours import _validate_polygon,signed_area
        _validate_polygon(uv); area=abs(signed_area(uv))
        if error>1e-5*scale: raise ValueError('nonplanar port; trim with an explicit plane')
        out.append({'id':i,'center_mm':center.tolist(),'area_mm2':float(area),'planarity_error_mm':error})
    # Compute EONMesh's exact order by sorted-vertex centroid, not loop traversal order.
    out.sort(key=lambda item:item['center_mm'])
    for i,p in enumerate(out,1): p['id']=i
    return out


def match_ports(openings, specs, tolerance_mm):
    if not np.isfinite(tolerance_mm) or tolerance_mm<=0: raise ValueError('positive port match tolerance required')
    specs=list(specs)
    if len(specs)!=len(openings) or len(specs)<2: raise ValueError('one explicitly named and tagged port per opening required')
    assigned={}; names=set(); tags=set()
    for item in specs:
        tag=item['tag']; name=item['name']; center=np.asarray(item['center_mm'],float)
        if type(tag)!=int or not(tag in (1,2) or 100<=tag<=2147483647) or tag in tags or not isinstance(name,str) or not name or name in names or center.shape!=(3,) or not np.isfinite(center).all(): raise ValueError('invalid or duplicate port semantics')
        matches=[p['id'] for p in openings if np.linalg.norm(np.asarray(p['center_mm'])-center)<=tolerance_mm]
        if len(matches)!=1 or matches[0] in assigned: raise ValueError('ambiguous, missing or duplicate geometric port match')
        assigned[matches[0]]={'id':matches[0],'tag':tag,'name':name}; tags.add(tag); names.add(name)
    if 1 not in tags: raise ValueError('exactly one explicit inlet tag 1 required')
    return [assigned[i] for i in sorted(assigned)]


def export_bundle(directory,surface,ports,*,max_volume_mm3=1.,tolerance_mm=1.,provenance=None,wall_thickness_mm=None,wall_layers=1,include_vtp=False):
    """Export open, connected lumen; explicit port centers identify boundary labels.

    Optional wall is a user-assumed EONMesh extrusion, never measured wall thickness.
    """
    from ..reconstruction import Surface, write_obj, write_vtp

    if Path(directory).is_symlink(): raise FileExistsError(directory)
    root=Path(directory).resolve()
    if root.exists(): raise FileExistsError(root)
    if not np.isfinite(max_volume_mm3) or max_volume_mm3<=0: raise ValueError('positive volume target required')
    if not isinstance(surface,Surface): raise TypeError('Surface required')
    q=surface.quality()
    if q['components']!=1 or q['nonmanifold_edges'] or not q['boundary_edges']: raise ValueError('one connected open lumen required')
    openings=port_geometry(surface); labels=match_ports(openings,ports,tolerance_mm)
    cfg={'version':1,'units':'mm','geometry':{'type':'surface','path':'geometry/lumen.obj','ports':[{'id':x['id'],'tag':x['tag']} for x in labels],'max_volume':float(max_volume_mm3)}}
    if wall_thickness_mm is not None:
        if not np.isfinite(wall_thickness_mm) or wall_thickness_mm<=0 or type(wall_layers)!=int or wall_layers<1: raise ValueError('invalid assumed wall thickness')
        cfg['geometry']['wall']={'thickness':float(wall_thickness_mm),'layers':wall_layers}
    root.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.eonmedimage-',dir=root.parent))
    try:
        (stage/'geometry').mkdir(); write_obj(surface,stage/'geometry/lumen.obj')
        if include_vtp: write_vtp(surface,stage/'geometry/lumen.vtp')
        dump_json(stage/'spatial.json',{'coordinate_system':'LPS','units':'mm','geometry_coordinates':'physical'})
        dump_json(stage/'anatomy.json',{'ports':[{**g,**l} for g,l in zip(openings,labels)],'wall_thickness_source':'user_assumption' if wall_thickness_mm is not None else 'not_provided'})
        # Only structured nonidentifying operation records; do not copy input file paths or DICOM headers.
        operations = {'threshold','region_grow','level_set','marching_cubes','plane_clip',
                      'taubin_fixed_rims','contour_loft','synthetic'}
        if provenance is not None and (not isinstance(provenance,list) or any(not isinstance(x,str) or x not in operations for x in provenance)): raise ValueError('provenance must use approved operation identifiers')
        dump_json(stage/'provenance.json',{'software':'EONMedImage','version':__version__,'operations':provenance or [],'privacy':'local research data; no claim of patient anonymization'})
        dump_json(stage/'quality.json',q); dump_json(stage/'eonmesh.json',cfg)
        manifest={'schema':'eonmedimage.medical-geometry-bundle','version':1,'files':{p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}}
        dump_json(stage/'manifest.json',manifest); check_bundle(stage)
        if root.exists(): raise FileExistsError(root)
        os.rename(stage,root)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return root


def check_bundle(directory):
    root=Path(directory).resolve(); manifest=json.loads((root/'manifest.json').read_text())
    if manifest.get('schema')!='eonmedimage.medical-geometry-bundle' or manifest.get('version')!=1 or not isinstance(manifest.get('files'),dict): raise ValueError('unsupported bundle schema')
    files=manifest['files']; required={'geometry/lumen.obj','spatial.json','anatomy.json','provenance.json','quality.json','eonmesh.json'}
    if not required<=files.keys(): raise ValueError('incomplete bundle')
    if any(p.is_symlink() for p in root.rglob('*')): raise ValueError('bundle contains symlink')
    present={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}-{'manifest.json'}
    if set(files)!=present: raise ValueError('manifest file set differs from bundle contents')
    for name,expected in files.items():
        relative=Path(name); p=root/relative
        if relative.is_absolute() or '..' in relative.parts or not p.is_file() or digest(p)!=expected: raise ValueError('bundle checksum or path mismatch')
    spatial=json.loads((root/'spatial.json').read_text()); recipe=json.loads((root/'eonmesh.json').read_text()); anatomy=json.loads((root/'anatomy.json').read_text())
    if spatial.get('coordinate_system')!='LPS' or spatial.get('units')!='mm' or recipe.get('version')!=1 or recipe.get('units')!='mm' or recipe['geometry']['path']!='geometry/lumen.obj' or recipe['geometry']['type']!='surface' or recipe['geometry']['ports']!=[{'id':x['id'],'tag':x['tag']} for x in anatomy['ports']]: raise ValueError('inconsistent bundle semantics')
    return manifest
