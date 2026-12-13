"""One licensed, de-identified SlicerHeart real 4D Flow case.

Upstream package loads and validates its released case files. EONMedImage
independently integrates the upstream corrected velocity and annotations.
Not a test of raw vendor DICOM decoding, unwrapping or clinical accuracy.
Only aggregate numerical comparisons leave the temporary directory.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from eonmedimage.hemodynamics.flow import FlowSeries
from eonmedimage.hemodynamics.reference import spatial_from_affine,sampled_reference_plane,compare_periodic

CASE='Patient0004'
def run():
    from slicerheart_4dflow.testing_data import clinical_test_data
    from slicerheart_4dflow.slicer_io import load_case,plane_lumen
    with TemporaryDirectory(prefix='eon-real-flow-') as tmp:
        root=clinical_test_data(revision='rev002',cases=[CASE],base_dir=tmp)
        case=load_case(root,CASE,world='LPS')
        if case['manifest']['license']!='CC BY 4.0' or not case['has_outputs']: raise ValueError('published licensed data required')
        times=np.asarray(case['time_ms'],float)*.001; times-=times[0]
        period=float(case['rr_ms'])*.001
        velocity=np.asarray(case['velocity_t']).transpose(0,3,2,1,4)*.001
        series=FlowSeries(velocity,times,spatial_from_affine(case['voxel_to_world']))
        ms=spatial_from_affine(case['lumen_labelmap_voxel_to_world'])
        step=float(case['flows'].get('sampling_distance_mm',1.))
        results=[]; computed={}
        for name,reference in case['flows']['planes'].items():
            p=case['planes'][name]
            mask=np.asarray(plane_lumen(case,name,'labelmap')).transpose(2,1,0).astype(bool)
            q=sampled_reference_plane(series,mask,ms,p['centre'],p['normal'],float(p['radius']),step)
            reference_q=np.asarray(reference['flow_rate_ml_s'],float)*1e-6
            compare=compare_periodic(times,q,reference_q,period)
            # Cross-software sampling agreement, not a physiological gold standard.
            computed[name]=q
            results.append({'plane':len(results)+1,**compare})
        if not results: raise ValueError('no measured reference planes')
        other=[]
        for source,ref in case.get('references',{}).items():
            for name,value in ref['planes'].items():
                if name not in computed or 'net_volume_mL' not in value: continue
                expected=float(value['net_volume_mL'])*int(value.get('plane_normal_sign',1))
                # Match released study's frame-mean integration convention.
                actual=float(np.mean(computed[name])*period*1e6)
                other.append({'source':source,'computed_net_ml':actual,'reference_net_ml':expected,'difference_ml':actual-expected})
        return {'dataset':'JolleyLab/slicerheart_4dflow TestingData rev002','license':'CC BY 4.0',
                'scope':'one real scanner case, corrected velocities, cross-software plane quadrature only',
                'plane_count':len(results),'planes':results,'independent_reference_differences_ml':other,
                'all_pass':all(x['peak_normalized_max_error']<=.03 for x in results)}

if __name__=='__main__':
    import sys
    report=run()
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2,allow_nan=False))
    if not report['all_pass']: raise SystemExit(1)
