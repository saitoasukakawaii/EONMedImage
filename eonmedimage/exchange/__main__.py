"""Independent native exchange CLI (does not alter AI pipeline CLI)."""
import argparse
import json
from pathlib import Path
import sys
from .native_cardio1d import export_native,verify_native
from .bundle import digest
from .port_crosswalk import crosswalk
from .registered_flow import transform_flow
from ..hemodynamics.flow import read_flow,write_flow
from ..hemodynamics.boundary_map import export_patch


def main(argv=None):
    p=argparse.ArgumentParser(prog='python -m eonmedimage.exchange')
    s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('native1d-export'); a.add_argument('network'); a.add_argument('spec'); a.add_argument('output')
    a=s.add_parser('native1d-check'); a.add_argument('directory')
    a=s.add_parser('crosswalk'); a.add_argument('native'); a.add_argument('mesh'); a.add_argument('spec'); a.add_argument('output')
    a=s.add_parser('registered-flow'); a.add_argument('flow'); a.add_argument('spec'); a.add_argument('output')
    a=s.add_parser('registered-boundary'); a.add_argument('mesh'); a.add_argument('flow'); a.add_argument('spec'); a.add_argument('output')
    a=s.add_parser('coupled-prepare'); a.add_argument('native'); a.add_argument('spec'); a.add_argument('output')
    a=s.add_parser('coupled-check'); a.add_argument('directory')
    a=s.add_parser('audit-windows'); a.add_argument('history'); a.add_argument('spec'); a.add_argument('output')
    a=s.add_parser('network-sensitivity'); a.add_argument('network'); a.add_argument('spec'); a.add_argument('output')
    a=s.add_parser('dissection-graph'); a.add_argument('directory'); a.add_argument('spec'); a.add_argument('output')
    a=s.add_parser('native-profile'); a.add_argument('mesh'); a.add_argument('mapped'); a.add_argument('spec'); a.add_argument('output')
    args=p.parse_args(argv)
    try:
        if args.cmd=='native1d-check': print(json.dumps(verify_native(args.directory),indent=2)); return 0
        if args.cmd=='coupled-check':
            from .coupled_case import verify_coupled
            print(json.dumps(verify_coupled(args.directory),indent=2)); return 0
        spec=json.loads(Path(args.spec).read_text(encoding='utf-8'))
        if args.cmd=='coupled-prepare':
            from .coupled_case import prepare_coupled
            prepare_coupled(args.native,spec,args.output); return 0
        if args.cmd in ('audit-windows','network-sensitivity','dissection-graph','native-profile'):
            if args.cmd=='audit-windows':
                from .window_audit import audit_windows,read_native_csv
                result=audit_windows(read_native_csv(args.history),**spec)
            elif args.cmd=='network-sensitivity':
                from .scenario_sensitivity import evaluate_scenarios
                from .native_cardio1d import read_network_bundle
                result=evaluate_scenarios(read_network_bundle(args.network),**spec)
            elif args.cmd=='dissection-graph':
                from .dissection_graph import dissection_graph
                from .dissection import load_dissection
                result=dissection_graph(load_dissection(args.directory),**spec)
            else:
                from .profile_projection import prepare_profile
                result=prepare_profile(args.mesh,args.mapped,spec)
            with open(args.output,'x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
            return 0 if result.get('passed',True) else 2
        if args.cmd=='native1d-export': export_native(args.network,spec,args.output); return 0
        if args.cmd=='crosswalk':
            out=crosswalk(args.native,args.mesh,spec)
            with open(args.output,'x',encoding='utf-8') as f: json.dump(out,f,indent=2,allow_nan=False)
            return 0
        if args.cmd=='registered-flow':
            flow=transform_flow(read_flow(args.flow),**spec)
            write_flow(flow,args.output)
            # A standalone transformed field retains its source and reviewed transform.
            receipt={'schema':'eonmedimage.rigid-flow-registration','version':1,
                     'source_sha256':digest(args.flow),'output_sha256':digest(args.output),'registration':spec}
            with open(str(args.output)+'.registration.json','x',encoding='utf-8') as f:
                json.dump(receipt,f,indent=2,allow_nan=False)
            return 0
        if args.cmd=='registered-boundary':
            if set(spec)-{'registration','tag','target_outward_m3_s','max_correction_m_s'}: raise ValueError('unknown mapping spec fields')
            flow=transform_flow(read_flow(args.flow),**spec['registration'])
            out=export_patch(args.mesh,spec['tag'],flow,args.output,target_outward_m3_s=spec.get('target_outward_m3_s'),
                             max_correction_m_s=spec.get('max_correction_m_s',.2),
                             registration_receipt={'source_flow_sha256':digest(args.flow),'registration':spec['registration']})
            print(json.dumps(out,indent=2,allow_nan=False)); return 0
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,ImportError) as exc:
        print('exchange: '+str(exc),file=sys.stderr); return 2

if __name__=='__main__': raise SystemExit(main())
