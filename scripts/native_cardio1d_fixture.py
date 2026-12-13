"""Create a new tapered Y fixture using production centerline export."""
import json
from pathlib import Path
import sys
from eonmedimage.exchange.network_workflow import export_network
from eonmedimage.exchange.native_cardio1d import export_native
def main():
    root=Path(sys.argv[1]).resolve(); root.mkdir(parents=True,exist_ok=False)
    data={'coordinate_system':'LPS','units':'mm','paths':[
         {'points':[[0,0,0],[0,0,6],[0,0,10],[-6,0,18]],'radii_mm':[3,2.9,2.8,2.5]},
         {'points':[[0,0,0],[0,0,6],[0,0,10],[6,0,18]],'radii_mm':[3,2.9,2.8,2.6]}]}
    (root/'paths.json').write_text(json.dumps(data))
    spec={'paths_json':'paths.json','outlet_tags':[2,100],'density_kg_m3':1060.,'viscosity_pa_s':.004,
         'wall_default':{'young_pa':700000.,'thickness_mm':.25,'source':'user_assumption'}}
    n=export_network(spec,root,root/'neutral')
    export_native(n,{'reviewed':True,'reference_pressure_pa':10000.,'external_pressure_pa':0.,
           'pressure_reference':'common_static_pressure_datum','period_s':.8,'max_dx_m':.001},root/'native')
if __name__=='__main__': main()
