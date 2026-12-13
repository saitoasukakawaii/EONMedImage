"""Create new native tapered Y with explicitly varying thickness and live RCRs."""
import json
from pathlib import Path
import sys
from eonmedimage.exchange.network_workflow import export_network
from eonmedimage.exchange.native_cardio1d import export_native,read_network_bundle
from eonmedimage.exchange.coupled_case import prepare_coupled,verify_coupled
from eonmedimage.exchange.window_audit import read_native_csv,audit_windows

def setup(root):
    root.mkdir(parents=True,exist_ok=False)
    paths={'coordinate_system':'LPS','units':'mm','paths':[
        {'points':[[0,0,0],[0,0,5],[0,0,10],[-6,0,18]],'radii_mm':[3,2.9,2.8,2.5]},
        {'points':[[0,0,0],[0,0,5],[0,0,10],[6,0,18]],'radii_mm':[3,2.9,2.8,2.6]}]}
    (root/'paths.json').write_text(json.dumps(paths))
    spec={'paths_json':'paths.json','outlet_tags':[2,100],'density_kg_m3':1060.,'viscosity_pa_s':.004,
       'wall':{'b0001':{'young_pa':7e5,'thickness_mm':[.25,.3,.23],'source':'user_assumption'},
               'b0002':{'young_pa':7e5,'thickness_mm':[.23,.2],'source':'user_assumption'},
               'b0003':{'young_pa':7e5,'thickness_mm':[.23,.28],'source':'user_assumption'}}}
    neutral=export_network(spec,root,root/'neutral')
    native=export_native(neutral,{'reviewed':True,'reference_pressure_pa':10000.,'external_pressure_pa':0.,
            'pressure_reference':'common_static_pressure_datum','period_s':.8,'max_dx_m':.001,
            'allow_variable_wall':True},root/'native')
    def reservoir(p):return {'compliance_m3_pa':1e-9,'zero_pressure_volume_m3':1e-6,
              'initial_pressure_pa':p,'external_pressure_pa':0.}
    loads={str(tag):{'rcr':{'Rp_pa_s_m3':2e8,'Rd_pa_s_m3':8e8,'C_m3_pa':1e-10,
         'distal_pressure_pa':9990.,'initial_capacitor_pressure_pa':10000.},
         'zero_pressure_volume_m3':1e-6,'external_pressure_pa':0.} for tag in (2,100)}
    cs={'reviewed':True,'nonoverlapping':True,'pressure_reference':'common_static_pressure_datum',
        'source':reservoir(10010.),'return_reservoir':reservoir(9990.),
        'root_resistance_pa_s_m3':2e8,'return_resistance_pa_s_m3':1e9,'terminal_loads':loads,'period_s':.8}
    prepare_coupled(native,cs,root/'case');verify_coupled(root/'case')

def audit(root):
    binding=json.loads((root/'case/bindings.json').read_text())
    result=audit_windows(read_native_csv(root/'history.csv'),port_ids=[x['native_node'] for x in binding['bindings']],
          abs_volume_m3=1e-16,abs_pressure_pa=1e-5,abs_work_j=1e-12,global_volume_tol_m3=1e-12)
    (root/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':
    {'setup':setup,'audit':audit}[sys.argv[1]](Path(sys.argv[2]).resolve())
