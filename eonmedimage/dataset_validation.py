"""Local-only reference segmentation evaluation; never downloads patient images."""
import json
from pathlib import Path
from .io.volume import read_volume
from .validation import segmentation_metrics
from .exchange.bundle import digest


def evaluate(spec_path):
    spec_path=Path(spec_path).resolve()
    spec=json.loads(spec_path.read_text(encoding='utf-8'))
    if set(spec)!={'dataset_doi','license','cases'} or not all(isinstance(spec[k],str) and spec[k].strip() for k in ('dataset_doi','license')) or not isinstance(spec['cases'],list) or not spec['cases']:
        raise ValueError('dataset DOI, license and explicit case list required')
    result=[]; seen=set()
    for case in spec['cases']:
        if set(case)!={'case','reference','prediction'} or type(case['case'])!=int or case['case']<1 or case['case'] in seen:
            raise ValueError('unique anonymous integer case IDs required')
        seen.add(case['case'])
        ref=spec_path.parent/case['reference']; pred=spec_path.parent/case['prediction']
        r=read_volume(ref,'mask'); p=read_volume(pred,'mask')
        result.append({'case':case['case'],'reference_sha256':digest(ref),'prediction_sha256':digest(pred),
                       'metrics':segmentation_metrics(p,r)})
    return {'dataset_doi':spec['dataset_doi'],'license_declared_by_user':spec['license'],
            'cases':result,'scope':'local_reference_mask_evaluation_not_clinical_validation'}
