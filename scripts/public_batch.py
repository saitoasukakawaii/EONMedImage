"""Pinned public CTA reference masks: new cases only; no image/mesh upload."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen,Request
import numpy as np
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import read_volume,write_volume
from eonmedimage.exchange.bundle import digest
from eonmedimage.reconstruction import mask_to_surface
from scipy.ndimage import label,generate_binary_structure

REPO='https://huggingface.co/datasets/MedOtter/Aortic-Dissection-Graz'
REV='9362798dc223dcddb3b7db3701fb4301eba2cc5f'
API='https://huggingface.co/api/datasets/MedOtter/Aortic-Dissection-Graz'
def get(url,limit):
    with urlopen(Request(url,headers={'User-Agent':'EONMedImage-reference-audit/1'}),timeout=120) as f:
        data=f.read(limit+1)
    if len(data)>limit: raise ValueError('reference download exceeds budget')
    return data

def case(n):
    stem=f'cta{n:02d}s'; folder='dataset/'+stem
    metadata=json.loads(get(f'{API}/tree/{REV}/{folder}',1_000_000))
    records={Path(f['path']).name:f for f in metadata}
    out={}
    with TemporaryDirectory(prefix='eon-cta-batch-') as tmp:
        root=Path(tmp)
        for short in ('true','false'):
            name=f'{short}lumen{n:02d}.seg.nrrd'
            record=records[name]; lfs=record.get('lfs') or {}
            sha=lfs.get('oid') or lfs.get('sha256')
            if not isinstance(sha,str) or len(sha)!=64: raise ValueError('pinned file SHA256 unavailable')
            p=root/name; p.write_bytes(get(f'{REPO}/resolve/{REV}/{folder}/{name}',10_000_000))
            if digest(p)!=sha or p.stat().st_size!=record['size']: raise ValueError('pinned mask hash or size mismatch')
            v=read_volume(p,'mask')
            bounds=[np.flatnonzero(np.any(v.data,axis=tuple(i for i in range(3) if i!=ax))) for ax in range(3)]
            if any(not len(x) for x in bounds): raise ValueError('empty public mask')
            lo=np.array([max(0,x[0]-2) for x in bounds]); hi=np.array([min(s,x[-1]+3) for x,s in zip(bounds,v.shape)])
            if np.prod(hi-lo)>35_000_000: raise ValueError('ROI exceeds declared memory budget')
            crop=ImageVolume(v.data[tuple(slice(a,b) for a,b in zip(lo,hi))],Spatial(v.spatial.world(lo),v.spatial.spacing,v.spatial.direction),'mask')
            del v
            dest=root/(short+'.npz'); write_volume(crop,dest); r=read_volume(dest,'mask')
            if not r.spatial.same(crop.spatial) or not np.array_equal(r.data,crop.data): raise ValueError('mask IO changed')
            surface=mask_to_surface(r); q=surface.quality()
            vol=float(r.data.sum()*np.prod(r.spatial.spacing)); err=float(q['signed_volume_mm3']/vol-1)
            _,ncomp=label(r.data,generate_binary_structure(3,1))
            out[short]={'sha256':sha,'io_dice':1.,'volume_mm3':vol,'surface_relative_error':err,
                        'voxel_face_components':ncomp,'surface_components':q['components'],
                        'reconstruction_level':surface.reconstruction_level,'original_duplicate_faces':surface.original_duplicate_faces,
                        'unused_vertices_compacted':surface.unused_vertices_compacted,
                        'fallback_vertex_manifold_checked':bool(surface.original_duplicate_faces),
                        'open_edges':q['boundary_edges'],'nonmanifold_edges':q['nonmanifold_edges'],
                        'pass':bool(abs(err)<=.05 and not q['boundary_edges'] and not q['nonmanifold_edges'])}
            del crop,r,surface
    return {'case':n,'results':out}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('output',type=Path); p.add_argument('--cases',nargs='+',type=int,default=[2,9,13,19,40])
    args=p.parse_args()
    if len(set(args.cases))!=len(args.cases) or any(not 1<=n<=40 for n in args.cases): raise ValueError('unique IDs 1–40 required')
    rows=[]
    for n in args.cases:
        try:
            row=case(n)
        except Exception as exc:
            # Preserve partial receipts and fail gate; don't silently omit failed cases.
            row={'case':n,'error':type(exc).__name__+': '+str(exc)}
        rows.append(row); print(json.dumps(row,allow_nan=False),flush=True)
    result={'dataset':'Mayer et al. 2024, 10.1038/s41597-024-03284-2; 10.6084/m9.figshare.22269091.v1',
            'license':'CC BY 4.0','rehost_revision':REV,'scope':'reference IO/surface reconstruction; not prediction',
            'cases':rows,'all_pass':all('results' in r and all(x['pass'] for x in r['results'].values()) for r in rows)}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    if not result['all_pass']: raise SystemExit(1)
