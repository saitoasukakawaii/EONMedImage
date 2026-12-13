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
    args=p.parse_args(argv)
    try:
        if args.cmd=='native1d-check': print(json.dumps(verify_native(args.directory),indent=2)); return 0
        spec=json.loads(Path(args.spec).read_text(encoding='utf-8'))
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
