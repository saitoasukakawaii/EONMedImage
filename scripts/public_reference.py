"""One public reference case, masks only; report quantitative geometry and IO.

No raw CTA, learned segmentation, patient-level FSI or dataset redistribution.
Only the aggregate JSON report is retained.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import urllib.request
import numpy as np
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import read_volume,write_volume
from eonmedimage.exchange.bundle import digest
from eonmedimage.reconstruction import mask_to_surface
from eonmedimage.validation import segmentation_metrics

REV='9362798dc223dcddb3b7db3701fb4301eba2cc5f'
BASE='https://huggingface.co/datasets/MedOtter/Aortic-Dissection-Graz/resolve/'+REV+'/dataset/cta01s/'
SOURCES={'true_lumen':('truelumen01.seg.nrrd','1b0ec0cf8233278e4ab1d057a339a2c13dd1c41f3152d877cb68115d42c0a5cd'),
         'false_lumen':('falselumen01.seg.nrrd','51fb9adb4425d744c9f15dfd69319f993043722290c92946203d7a7b74ecf586')}


def check_case():
    report={}
    with TemporaryDirectory(prefix='eon-public-mask-') as tmp:
        root=Path(tmp)
        for label,(name,sha) in SOURCES.items():
            dest=root/name
            with urllib.request.urlopen(BASE+name,timeout=60) as stream, dest.open('xb') as out:
                chunk=stream.read(1_000_001)
                if len(chunk)>1_000_000: raise ValueError('unexpected public mask size')
                out.write(chunk)
            if digest(dest)!=sha: raise ValueError('public mask checksum differs')
            # Rehost's binarized, aligned reference mask; crop to bounding box + margin.
            v=read_volume(dest,'mask'); data=v.data.astype(bool)
            bounds=[np.flatnonzero(np.any(data,axis=tuple(i for i in range(3) if i!=ax))) for ax in range(3)]
            if any(not len(x) for x in bounds): raise ValueError('empty reference mask')
            lo=np.array([max(0,x[0]-2) for x in bounds]); hi=np.array([min(n,x[-1]+3) for x,n in zip(bounds,data.shape)])
            if np.prod(hi-lo)>25_000_000: raise ValueError('public ROI exceeds test budget')
            crop=ImageVolume(data[tuple(slice(a,b) for a,b in zip(lo,hi))],Spatial(v.spatial.world(lo),v.spatial.spacing,v.spatial.direction),'mask')
            p=root/(label+'.npz'); write_volume(crop,p)
            restored=read_volume(p,'mask')
            if not restored.spatial.same(crop.spatial) or not np.array_equal(restored.data,crop.data):
                raise ValueError('reference IO changed physical grid or mask')
            # Exact roundtrip gives Dice=1; this is IO validation, not predictive segmentation.
            s=mask_to_surface(restored); q=s.quality()
            voxel_volume=float(crop.data.sum()*np.prod(crop.spatial.spacing))
            error=q['signed_volume_mm3']/voxel_volume-1
            if q['boundary_edges'] or q['nonmanifold_edges'] or not np.isfinite(error) or abs(error)>.05:
                raise ValueError('reference reconstruction outside declared 5% volume gate')
            report[label]={'mask_sha256':sha,'io_dice':1.,'voxel_volume_mm3':voxel_volume,
                           'surface_volume_mm3':q['signed_volume_mm3'],'relative_volume_error':error,
                           'surface_components':q['components'],'boundary_edges':q['boundary_edges'],
                           'nonmanifold_edges':q['nonmanifold_edges']}
    return {'dataset_doi':'10.6084/m9.figshare.22269091.v1','paper_doi':'10.1038/s41597-024-03284-2',
            'license':'CC BY 4.0 per publication','rehost_revision':REV,
            'scope':'reference-mask IO and reconstruction only','results':report}


if __name__=='__main__':
    import sys
    result=check_case()
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))
