"""Local-only Streamlit launcher and whitelisted research CLI workflow."""
from pathlib import Path
import sys
import subprocess
from importlib.util import find_spec

ACTIONS={
 'Seeded CTA anatomy':('anatomy-seeded',('CTA intensity','Reviewed envelope mask','Semantic seed labels','New label file')),
 'Reviewed tear morphometry':('tear-morphometry',('Reviewed tear specification JSON','New tear morphometry JSON')),
 'Tear contact candidates':('tear-candidates',('True lumen mask','False lumen mask','New candidate JSON')),
 'Verify segmentation edit proposal':('label-edit-verify',('Original label volume','Unreviewed proposal NPZ')),
 'Multiplanar reformat (MPR)':('mpr',('Reviewed MPR specification JSON','New MPR NPZ')),
 'Curved planar reformat (CPR)':('cpr',('Reviewed CPR specification JSON','New CPR NPZ')),
 'Export manual DICOM SEG':('dicom-seg',('Reviewed manual SEG specification JSON','New local DICOM SEG')),
 'Verify manual DICOM SEG':('dicom-seg-verify',('Reviewed manual SEG specification JSON','Existing local DICOM SEG')),
 'Verified volume exchange':('volume-exchange',('Reviewed volume exchange specification JSON','New exchange directory')),
 'Verify volume exchange bundle':('volume-exchange-verify',('Original volume','Existing exchange directory')),
 'Paired-phase CTA remodeling':('phase-remodeling',('Reviewed paired-phase specification JSON','New remodeling JSON')),
 'Longitudinal dissection profile':('longitudinal-profile',('Reviewed longitudinal specification JSON','New longitudinal profile JSON')),
 'Dissection section profile':('section-profile',('Reviewed section profile specification JSON','New section profile JSON')),
 'Normal wall thickness':('wall-normal',('Inner mask','Outer envelope mask','New thickness NPZ')),
 'Calibrated MR DICOM':('velocity-dicom',('Reviewed DICOM specification JSON','New calibrated flow NPZ')),
 'Map MRI to mesh patch':('map-boundary',('Verified EONMesh directory','Calibrated flow NPZ','Boundary mapping JSON','New nodal velocity NPZ')),
 'Cardio 0D / 1D network':('network-export',('Reviewed network specification JSON','New network directory')),
 'Check dissection anatomy':('dissection-check',('Reviewed dissection directory',)),
 'Prepare 3D FSI':('prepare-fsi',('Reviewed dissection directory','Explicit physical case JSON','New case directory')),
 'Execute prepared FSI':('run-prepared',('Prepared case directory','Local EONSim executable')),
 'AI local inference':('ai-inference',('Frozen local inference request JSON','New evidence directory')),
 'AI check candidate':('ai-check',('Frozen local inference request JSON','Existing evidence directory','External evidence SHA256')),
}


def command(action,paths):
    if action not in ACTIONS or len(paths)!=len(ACTIONS[action][1]) or any(not isinstance(x,str) or not x.strip() or x.startswith('-') for x in paths):
        raise ValueError('choose workflow and complete all local paths')
    if action in ('AI local inference','AI check candidate'):
        import re
        args=[str(Path(x).expanduser().absolute()) for x in paths[:2]]
        verb='run' if action=='AI local inference' else 'check'
        if verb=='check':
            if not re.fullmatch(r'[0-9a-f]{64}',paths[2]): raise ValueError('external SHA256 required')
            args.append(paths[2])
        return [sys.executable,'-m','eonmedimage.ai_pipeline.local_inference',verb,*args]
    return [sys.executable,'-m','eonmedimage',ACTIONS[action][0],*[str(Path(x).expanduser().absolute()) for x in paths]]


def execute(action,paths,timeout_s=1800):
    if type(timeout_s)!=int or not 1<=timeout_s<=3600: raise ValueError('invalid local workbench timeout')
    args=command(action,paths)
    if action=='Execute prepared FSI': args.extend(['--timeout-s',str(max(1,timeout_s-5))])
    r=subprocess.run(args,capture_output=True,text=True,timeout=timeout_s)
    return r.returncode,r.stdout,r.stderr


def launch(port=8502):
    if type(port)!=int or not 1<=port<=65535: raise ValueError('invalid local port')
    if find_spec('streamlit') is None: raise RuntimeError('install eonmedimage[gui]')
    return subprocess.call([sys.executable,'-m','streamlit','run',str(Path(__file__).with_name('workbench_app.py')),
                '--server.address=127.0.0.1',f'--server.port={port}','--server.headless=true',
                '--browser.gatherUsageStats=false','--server.fileWatcherType=none'])
