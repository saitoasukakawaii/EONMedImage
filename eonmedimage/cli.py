"""Small headless CLI; no implicit clinical decisions or upload."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile
from . import __version__
from .io.volume import read_volume,write_volume


def _json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def _threshold_value(text):
    # Preserve integer endpoints beyond the exact range of a double.
    try:
        return int(text)
    except ValueError:
        return float(text)


def main(argv=None):
    p=argparse.ArgumentParser(prog='eonmedimage',description=__doc__)
    p.add_argument('--version',action='version',version=__version__)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('dicom-list'); a.add_argument('directory')
    a=sub.add_parser('dicom-import'); a.add_argument('directory'); a.add_argument('output'); a.add_argument('--series-uid')
    a=sub.add_parser('inspect'); a.add_argument('input')
    a=sub.add_parser('gaussian', help='Smooth a 3D intensity volume on its original physical grid')
    a.add_argument('input'); a.add_argument('output')
    a.add_argument('--sigma-mm', type=float, required=True)
    a=sub.add_parser('morphology', help='Process a binary mask with a 3D ball in millimetres')
    a.add_argument('input'); a.add_argument('output')
    a.add_argument('--operation', choices=['dilate','erode','open','close'], required=True)
    a.add_argument('--radius-mm', type=float, required=True)
    a=sub.add_parser('distance', help='Compute physical voxel-center distances in millimetres')
    a.add_argument('input'); a.add_argument('output')
    a.add_argument('--mode', choices=['inside','outside','signed'], default='inside',
                   help='Signed distances are positive inside the mask')
    a=sub.add_parser('resample'); a.add_argument('input'); a.add_argument('output'); a.add_argument('--spacing',nargs=3,type=float,required=True); a.add_argument('--kind',choices=['intensity','mask','label'],default='intensity'); a.add_argument('--sigma-mm',type=float)
    a=sub.add_parser('segment', help='Threshold or grow six-connected regions from LPS seeds')
    a.add_argument('input'); a.add_argument('output')
    a.add_argument('--low', type=_threshold_value, required=True)
    a.add_argument('--high', type=_threshold_value, required=True)
    a.add_argument('--seed', nargs=3, type=float, action='append', metavar=('X','Y','Z'),
                   help='LPS position in millimetres, repeat to select more components')
    a=sub.add_parser('vessel-enhance', help='Enhance bright or dark tubes and export a source-grid candidate mask')
    a.add_argument('spec'); a.add_argument('output')
    for name in ('surface-export','surface-verify'):
        a=sub.add_parser(name)
        a.add_argument('source')
        a.add_argument('archive')
        a.add_argument('--labels', nargs='+', type=int, required=True)
        a.add_argument('--formats', nargs='+', choices=['obj','stl','vtp'], required=True)
        a.add_argument('--section-spec', action='store_true')
    a=sub.add_parser('surface'); a.add_argument('mask'); a.add_argument('output')
    a=sub.add_parser('paths'); a.add_argument('mask'); a.add_argument('output'); a.add_argument('--source',nargs=3,type=float,required=True); a.add_argument('--target',nargs=3,type=float,action='append',required=True)
    a=sub.add_parser('bundle'); a.add_argument('mask'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('branch-bundle', help='Export reviewed LPS branch seeds as an EONMesh medical bundle')
    a.add_argument('labels'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('branch-capped', help='Export closed VTP with refined caps and an EONMesh recipe')
    a.add_argument('labels'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('branch-capped-verify', help='Replay a closed branch from the source label volume')
    a.add_argument('labels'); a.add_argument('directory')
    a=sub.add_parser('branch-mesh-check', help='Check a closed branch and its EONMesh Tet4 result')
    a.add_argument('labels'); a.add_argument('branch'); a.add_argument('mesh')
    a=sub.add_parser('branch-study', help='Compare measured Tet4 quality on one reviewed wall')
    a.add_argument('labels'); a.add_argument('spec'); a.add_argument('output')
    a.add_argument('--spacings-mm', nargs='+', type=float, required=True,
                   help='2–6 distinct cap spacings replacing the single spacing in the capped spec')
    a.add_argument('--timeout-s', type=int, default=120, help='Time limit per EONMesh build')
    a=sub.add_parser('branch-study-verify', help='Recheck all passing candidates and their ranking')
    a.add_argument('labels'); a.add_argument('directory')
    a=sub.add_parser('openings'); a.add_argument('mask'); a.add_argument('spec')
    a=sub.add_parser('check'); a.add_argument('directory')
    a=sub.add_parser('phantom'); a.add_argument('output'); a.add_argument('--taper',type=float,default=0.)
    a=sub.add_parser('dissection'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('dissection-phantom'); a.add_argument('output')
    a=sub.add_parser('dissection-check'); a.add_argument('directory')
    a=sub.add_parser('dissection-interfaces'); a.add_argument('directory'); a.add_argument('output')
    a=sub.add_parser('dissection-tet'); a.add_argument('directory'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('dissection-plc'); a.add_argument('directory'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('prepare-fsi'); a.add_argument('directory'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('reference-evaluate'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('flow-import'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('flow-plane'); a.add_argument('flow'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('pcmri-unwrap'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('anatomy-seeded'); a.add_argument('cta'); a.add_argument('envelope'); a.add_argument('seeds'); a.add_argument('output')
    a=sub.add_parser('tear-morphometry'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('tear-candidates'); a.add_argument('true_lumen'); a.add_argument('false_lumen'); a.add_argument('output'); a.add_argument('--path')
    a=sub.add_parser('label-edit-verify'); a.add_argument('source'); a.add_argument('proposal')
    a=sub.add_parser('mpr'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('cpr'); a.add_argument('spec'); a.add_argument('output')
    for name in ('dicom-seg', 'dicom-seg-verify'):
        a=sub.add_parser(name); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('volume-exchange'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('volume-exchange-verify'); a.add_argument('source'); a.add_argument('directory')
    a=sub.add_parser('phase-remodeling'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('longitudinal-profile'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('section-profile'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('wall-normal'); a.add_argument('inner'); a.add_argument('outer'); a.add_argument('output'); a.add_argument('--max-ray-mm',type=float,default=15.)
    a=sub.add_parser('velocity-dicom'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('map-boundary'); a.add_argument('meshdir'); a.add_argument('flow'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('native-waveform'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('network-export'); a.add_argument('spec'); a.add_argument('output')
    a=sub.add_parser('run-prepared'); a.add_argument('directory'); a.add_argument('solver'); a.add_argument('--timeout-s',type=int,default=1800)
    a=sub.add_parser('gui'); a.add_argument('--port',type=int,default=8502)
    args=p.parse_args(argv)
    try:
        c=args.command
        if c == 'vessel-enhance':
            from .vessel_enhancement_io import run_spec
            report = run_spec(args.spec, args.output)
            keys = ('status', 'polarity', 'peak_response', 'candidate_voxels', 'candidate_volume_mm3')
            print(json.dumps({k: report[k] for k in keys}, allow_nan=False)); return 0
        if c=='label-edit-verify':
            from .label_editor import verify_files
            print(json.dumps(verify_files(args.source,args.proposal),indent=2,allow_nan=False)); return 0
        if c in ('mpr', 'cpr'):
            if c == 'mpr':
                from .mpr import reformat_spec
            else:
                from .vascular.cpr import reformat_spec
            meta=reformat_spec(args.spec,args.output)
            keys = ('shape', 'valid_pixels', 'projection', 'slab_thickness_mm', 'slab_step_mm', 'sample_count')
            print(json.dumps({k: meta[k] for k in keys if k in meta})); return 0
        if c in ('dicom-seg', 'dicom-seg-verify'):
            from .io.dicom_seg import exchange
            report=exchange(args.spec, args.output, verify_only=c=='dicom-seg-verify')
            print(json.dumps(report)); return 0
        if c=='volume-exchange':
            from .io.volume_exchange import export_spec
            report=export_spec(args.spec,args.output)
            print(json.dumps({'status':report['status'],'formats':list(report['artifacts'])})); return 0
        if c=='volume-exchange-verify':
            from .io.volume_exchange import verify_files
            print(json.dumps(verify_files(args.source,args.directory),indent=2,allow_nan=False)); return 0
        if c=='phase-remodeling':
            from .remodeling import measure_spec
            report=measure_spec(args.spec,args.output)
            status=report['registration']['status']
            print(json.dumps({'registration':status,'rejection_reasons':report['registration']['rejection_reasons']})); return 0 if status=='RESEARCH_GATES_PASSED' else 2
        if c=='longitudinal-profile':
            from .vascular.longitudinal_profile import measure_spec
            report=measure_spec(args.spec,args.output)
            print(json.dumps({'stations':len(report['stations']),'covered_arc_fraction':{k:v['covered_arc_fraction'] for k,v in report['summaries'].items()}})); return 0
        if c=='section-profile':
            from .vascular.section_profile import measure_spec
            report=measure_spec(args.spec,args.output)
            print(json.dumps({'stations':len(report['stations']),'valid_stations':sum(x['status']=='ok' for x in report['stations'])})); return 0
        if c=='dicom-list':
            from .io.dicom import list_series
            print(json.dumps(list_series(args.directory),indent=2)); return 0
        if c=='dicom-import':
            from .io.dicom import read_series
            write_volume(read_series(args.directory,args.series_uid),args.output); return 0
        if c=='inspect':
            v=read_volume(args.input); print(json.dumps({**v.spatial.to_dict(),'shape':v.shape,'range':[float(v.data.min()),float(v.data.max())]},indent=2)); return 0
        if c in ('gaussian','morphology','distance'):
            out = Path(args.output)
            if out.exists() or out.is_symlink():
                raise ValueError("a new output file is required")
            if c=='gaussian':
                from .preprocessing import gaussian
                result = gaussian(read_volume(args.input), args.sigma_mm)
            else:
                from .morphology import binary_morphology, distance_transform
                mask = read_volume(args.input, 'mask')
                result = (binary_morphology(mask, args.operation, args.radius_mm)
                          if c=='morphology' else distance_transform(mask, args.mode))
            write_volume(result, out)
            return 0
        if c=='resample':
            from .preprocessing import resample, gaussian
            v=read_volume(args.input,args.kind)
            if args.sigma_mm is not None: v=gaussian(v,args.sigma_mm)
            write_volume(resample(v,args.spacing),args.output); return 0
        if c=='segment':
            from .segmentation import threshold, region_grow
            v=read_volume(args.input); mask=region_grow(v,args.seed,args.low,args.high) if args.seed else threshold(v,args.low,args.high)
            write_volume(mask,args.output); return 0
        if c in ('surface-export','surface-verify'):
            from .io.surface_exchange import publish, verify, section_source
            anatomy = None
            if args.section_spec:
                from .vascular.section_profile import load_spec
                masks = load_spec(args.source,max_voxels=8_000_000)[0]
                volume,anatomy = section_source(masks)
            else:
                volume = read_volume(args.source,'label')
            action = publish if c=='surface-export' else verify
            report = action(volume,args.labels,args.formats,args.archive,anatomy=anatomy)
            print(json.dumps(dict(result='verified' if c=='surface-verify' else 'exported',
                                  layers=len(report['layers']),status=report['status'],
                                  border_labels=[r['label'] for r in report['layers'] if r['touches_border']])))
            return 0
        if c=='surface':
            from .reconstruction import mask_to_surface, write_obj, write_vtp
            s=mask_to_surface(read_volume(args.mask,'mask'))
            if args.output.lower().endswith('.obj'): write_obj(s,args.output)
            elif args.output.lower().endswith('.vtp'): write_vtp(s,args.output)
            else: raise ValueError('surface output must be OBJ or VTP')
            print(json.dumps(s.quality(),indent=2)); return 0
        if c=='paths':
            from .vascular.paths import image_paths
            from .exchange.bundle import dump_json
            paths=image_paths(read_volume(args.mask,'mask'),args.source,args.target)
            dump_json(args.output,{'coordinate_system':'LPS','units':'mm','paths':[{'points':x.points.tolist(),'radii_mm':x.radii.tolist()} for x in paths]}); return 0
        if c=='branch-bundle':
            from .exchange.branch_bundle import export_spec
            ports=export_spec(args.labels,args.spec,args.output)
            print(json.dumps(dict(ports=ports,units='mm'),indent=2,allow_nan=False)); return 0
        if c in ('branch-capped','branch-capped-verify'):
            from .exchange.capped_branch import export_capped, verify_capped
            report=(export_capped(args.labels,args.spec,args.output) if c=='branch-capped'
                    else verify_capped(args.labels,args.directory))
            print(json.dumps(report,indent=2,allow_nan=False)); return 0
        if c=='branch-mesh-check':
            from .exchange.branch_study import check_handoff
            print(json.dumps(check_handoff(args.labels,args.branch,args.mesh),indent=2,allow_nan=False))
            return 0
        if c in ('branch-study','branch-study-verify'):
            from .exchange.branch_study import export_study, verify_study
            report=(export_study(args.labels,args.spec,args.output,args.spacings_mm,timeout=args.timeout_s)
                    if c=='branch-study' else verify_study(args.labels,args.directory))
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0 if report['selected_index'] is not None else 2
        if c in ('bundle','openings'):
            from .exchange.bundle import export_bundle, port_geometry
            from .reconstruction import mask_to_surface, clip_plane
            spec=_json(args.spec); s=mask_to_surface(read_volume(args.mask,'mask'))
            for plane in spec['cuts']: s=clip_plane(s,plane['origin_mm'],plane['keep_normal'])
            if c=='openings': print(json.dumps(port_geometry(s),indent=2)); return 0
            export_bundle(args.output,s,spec['ports'],tolerance_mm=spec.get('tolerance_mm',1.),max_volume_mm3=spec.get('max_volume_mm3',1.),provenance=['marching_cubes','plane_clip'],wall_thickness_mm=spec.get('wall_thickness_mm'),wall_layers=spec.get('wall_layers',1),include_vtp=spec.get('include_vtp',False)); return 0
        if c=='check':
            from .exchange.bundle import check_bundle
            print(json.dumps(check_bundle(args.directory),indent=2)); return 0
        if c=='phantom':
            from .phantoms import tube
            dest=Path(args.output); dest.mkdir(parents=True,exist_ok=False)
            image,mask=tube(taper=args.taper); write_volume(image,dest/'image.npz'); write_volume(mask,dest/'reference_mask.npz'); return 0
        if c in ('dissection','dissection-phantom'):
            from .vascular.dissection import Dissection,Tear,phantom,from_combined_lumen
            from .exchange.dissection import export_dissection
            if c=='dissection-phantom': anatomy=phantom()
            else:
                spec=_json(args.spec); base=Path(args.spec).resolve().parent
                def read(name): return read_volume(base/name,'mask')
                tl,fl,flap=(read(spec[k]) for k in ('true_lumen','false_lumen','flap'))
                optional={k:read(spec[k]) for k in ('wall','thrombus') if k in spec}
                if 'allow_disconnected_false_lumen' in spec: optional['allow_disconnected_false_lumen']=spec['allow_disconnected_false_lumen']
                if 'combined_lumen' in spec:
                    if 'tears' in spec: raise ValueError('choose explicit tears or combined lumen, not both')
                    anatomy=from_combined_lumen(tl,fl,flap,read(spec['combined_lumen']),**optional)
                else:
                    anatomy=Dissection(tl,fl,flap,tuple(Tear(t['name'],read(t['path'])) for t in spec.get('tears',[])),**optional)
            export_dissection(args.output,anatomy); return 0
        if c=='dissection-check':
            from .exchange.dissection import check_dissection
            print(json.dumps(check_dissection(args.directory),indent=2)); return 0
        if c=='dissection-interfaces':
            from .exchange.dissection import load_dissection
            from .vascular.interfaces import write_dissection_interfaces
            meta=write_dissection_interfaces(load_dissection(args.directory),args.output)
            print(json.dumps(meta,indent=2)); return 0
        if c=='dissection-tet':
            from .exchange.dissection import load_dissection
            from .vascular.tetmesh import tetrahedralize,smooth_interfaces,export_tet_reference
            spec=_json(args.spec)
            if set(spec)-{'boundary_rules','smoothing','max_voxels'}: raise ValueError('unknown tet spec fields')
            mesh=tetrahedralize(load_dissection(args.directory),max_voxels=spec.get('max_voxels',100000))
            mesh,report=smooth_interfaces(mesh,**spec.get('smoothing',{'iterations':0}))
            export_tet_reference(mesh,spec['boundary_rules'],args.output)
            print(json.dumps(report,indent=2)); return 0
        if c=='dissection-plc':
            from .exchange.dissection import load_dissection
            from .vascular.tetmesh import tetrahedralize
            from .vascular.plc import smooth_joint,remesh_tetgen
            spec=_json(args.spec)
            if set(spec)-{'boundary_rules','smoothing','tetgen','max_voxels'}: raise ValueError('unknown PLC specification fields')
            mesh=tetrahedralize(load_dissection(args.directory),max_voxels=spec.get('max_voxels',100000))
            mesh,audit=smooth_joint(mesh,spec['boundary_rules'],**spec.get('smoothing',{}))
            report=remesh_tetgen(mesh,spec['boundary_rules'],args.output,**spec.get('tetgen',{}))
            print(json.dumps({'smoothing':audit,'remesh':report},indent=2)); return 0
        if c=='prepare-fsi':
            from .exchange.fsi_workflow import prepare_fsi
            prepare_fsi(args.directory,_json(args.spec),args.output); return 0
        if c=='reference-evaluate':
            from .dataset_validation import evaluate
            with open(args.output,'x',encoding='utf-8') as f:
                json.dump(evaluate(args.spec),f,indent=2,allow_nan=False)
            return 0
        if c=='pcmri-unwrap':
            import numpy as np
            from .hemodynamics.unwrap import corrected_pcmri
            from .hemodynamics.flow import write_waveform
            spec=_json(args.spec); base=Path(args.spec).resolve().parent
            anchors={tuple(x['index']):x['phase_rad'] for x in spec['anchors']}
            if len(anchors)!=len(spec['anchors']): raise ValueError('duplicate phase anchor')
            _,q,bg=corrected_pcmri(np.load(base/spec['phase_npy'],allow_pickle=False),
                np.load(base/spec['mask_npy'],allow_pickle=False),np.load(base/spec['stationary_npy'],allow_pickle=False),
                anchors,spec['venc_m_s'],spec['spacing_mm'])
            write_waveform(spec['times_s'],q,args.output)
            print(json.dumps({'background_phase_rad':bg.tolist()})); return 0
        if c=='anatomy-seeded':
            from .vascular.multilabel import seeded_anatomy
            labels,report=seeded_anatomy(read_volume(args.cta),read_volume(args.envelope,'mask'),read_volume(args.seeds,'label'))
            write_volume(labels,args.output); print(json.dumps(report,indent=2)); return 0
        if c=='tear-morphometry':
            from .vascular.tear_morphometry import measure_spec
            report=measure_spec(args.spec,args.output)
            print(json.dumps({'tears':len(report['tears']),'complete':sum(x['status']=='ok' for x in report['tears'])})); return 0
        if c=='tear-candidates':
            from .vascular.tear_candidates import contact_candidates
            from .vascular.paths import VesselPath
            path=None
            if args.path:
                doc=_json(args.path)
                if doc.get('coordinate_system')!='LPS' or doc.get('units')!='mm' or len(doc['paths'])!=1: raise ValueError('one explicitly reviewed LPS/mm centerline required')
                v=doc['paths'][0]; path=VesselPath(v['points'],v.get('radii_mm'))
            with open(args.output,'x',encoding='utf-8') as f:
                json.dump(contact_candidates(read_volume(args.true_lumen,'mask'),read_volume(args.false_lumen,'mask'),path=path),f,indent=2,allow_nan=False)
            return 0
        if c=='wall-normal':
            import numpy as np
            from .vascular.normal_thickness import normal_thickness
            result=normal_thickness(read_volume(args.inner,'mask'),read_volume(args.outer,'mask'),max_ray_mm=args.max_ray_mm)
            with open(args.output,'xb') as f:
                np.savez_compressed(f,points_mm=result['points_mm'],normals_lps=result['normals_lps'],thickness_mm=result['thickness_mm'],valid=result['valid'],report=np.array(json.dumps(result['report'])))
            print(json.dumps(result['report'],indent=2)); return 0
        if c=='velocity-dicom':
            from .io.velocity_dicom import import_velocity
            from .hemodynamics.flow import write_flow
            flow,report=import_velocity(_json(args.spec),Path(args.spec).resolve().parent); write_flow(flow,args.output)
            print(json.dumps(report,indent=2)); return 0
        if c=='map-boundary':
            from .hemodynamics.flow import read_flow
            from .hemodynamics.boundary_map import export_patch
            spec=_json(args.spec)
            if set(spec)-{'tag','target_outward_m3_s','max_correction_m_s'}: raise ValueError('unknown boundary map fields')
            report=export_patch(args.meshdir,spec['tag'],read_flow(args.flow),args.output,
                       target_outward_m3_s=spec.get('target_outward_m3_s'),max_correction_m_s=spec.get('max_correction_m_s',.2))
            print(json.dumps(report,indent=2)); return 0
        if c=='native-waveform':
            from .hemodynamics.boundary_map import native_waveform
            spec=_json(args.spec)
            with open(args.output,'x',encoding='utf-8') as f:
                json.dump(native_waveform(spec['times_s'],spec['outward_m3_s'],spec['period_s'],spec['profile']),f,indent=2,allow_nan=False)
            return 0
        if c=='network-export':
            from .exchange.network_workflow import export_network
            export_network(_json(args.spec),Path(args.spec).resolve().parent,args.output); return 0
        if c=='run-prepared':
            from .exchange.run_prepared import run_prepared
            print(json.dumps(run_prepared(args.directory,args.solver,timeout_s=args.timeout_s),indent=2)); return 0
        if c=='gui':
            from .workbench import launch
            return launch(args.port)
        if c=='flow-import':
            from .hemodynamics.flow import flow_from_components,write_flow
            spec=_json(args.spec); base=Path(args.spec).resolve().parent
            flow=flow_from_components([[base/p for p in row] for row in spec['frames']],spec['times_s'],basis=spec['basis'],velocity_units=spec['velocity_units']); write_flow(flow,args.output); return 0
        if c=='flow-plane':
            import numpy as np
            from .hemodynamics.flow import read_flow,write_waveform
            from .vascular.contours import Frame
            spec=_json(args.spec); base=Path(args.spec).resolve().parent; flow=read_flow(args.flow)
            f=Frame(spec['origin_mm'],spec['u'],spec['v'],spec['normal'])
            mask=np.load(base/spec['mask_npy'],allow_pickle=False)
            _,q=flow.sample_plane(f,spec['u_mm'],spec['v_mm'],mask); write_waveform(flow.times_s,q,args.output); return 0
        raise AssertionError(c)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,ImportError,AttributeError,BadZipFile,EOFError) as exc:
        print(f'eonmedimage: {exc}',file=sys.stderr); return 2


if __name__=='__main__': raise SystemExit(main())
