"""Active low-pressure native 0D/1D/3D full-period synthetic fixture.

No patients, physiological material fit or actual cardiac-period claim.
Complete original caps, explicit fixed-normal tangential ALE boundary model.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.ale_ports import prepare_ale,verify_ale
from eonmedimage.exchange.network_workflow import export_network
from eonmedimage.exchange.native_cardio1d import export_native,verify_native
from eonmedimage.exchange.port_crosswalk import match_patch_geometry
from eonmedimage.exchange.coupling_ledger import audit_ledger


def setup(root,cycles=3,phases=128,circumferential_support=False):
    if type(cycles)!=int or not 3<=cycles<=12 or type(phases)!=int or not 64<=phases<=512 or phases%4:
        raise ValueError('3–12 complete cycles and 64–512 phases divisible by 4 required')
    period=.8
    root.mkdir(parents=True,exist_ok=False)
    from eonmesh.bundle import build
    recipe={'version':1,'units':'mm','geometry':{'type':'tube',
        'stations':[{'x':0,'radius':20,'thickness':3},{'x':40,'radius':20,'thickness':3}],
        'sectors':8,'radial_layers':3,'growth':2.,'wall_layers':1,'axial_size':20.}}
    dump_json(root/'recipe.json',recipe);build(root/'recipe.json',root/'mesh')
    spec={'reviewed':True,'boundary_model':'reviewed_fixed_normal_full_cap',
          'ports':[{'tag':1,'axis':0,'solid_end_tag':11},{'tag':2,'axis':0,'solid_end_tag':12}],
          'wall_supports':[{'tag':14,'stiffness':20.,'damping':.5}],
          'physics':{'dt':period/phases,'steps':cycles*phases+2,'density':1060.,'viscosity':.004,'solid_density':1100.,'young':1e5,'poisson':.3},
          'solver':{'relative_tolerance':1e-9,'absolute_tolerance':1e-12,'maximum_iterations':30,
                    'fields':{k:{'residual_scale':v} for k,v in [('velocity',1e-3),('pressure',1e-7),('mesh',1e-4),('structure',1e-3)]}}}
    fixed=prepare_ale(root/'mesh',spec,root/'ale');report=verify_ale(root/'mesh',fixed)
    port=report['ports'][0]; r=port['equivalent_circular_radius_m']*1000
    point=np.array(port['pressure_center_lps_m'])*1000
    # 1D extension lies upstream of the 3D domain, shares only the reviewed
    # cap location, and has equal circular-equivalent reference area.
    start=point+20*np.array(port['outward_normal_lps'])
    paths={'coordinate_system':'LPS','units':'mm','paths':[{'points':[start.tolist(),point.tolist()],'radii_mm':[r,r]}]}
    dump_json(root/'paths.json',paths)
    neutral=export_network({'paths_json':'paths.json','outlet_tags':[2],'density_kg_m3':1060.,
              'viscosity_pa_s':.004,'wall_default':{'young_pa':7e5,'thickness_mm':.1*r,'source':'user_assumption'}},root,root/'neutral')
    native=export_native(neutral,{'reviewed':True,'reference_pressure_pa':.5,'external_pressure_pa':0.,
             'pressure_reference':'common_static_pressure_datum','period_s':.8,'max_dx_m':.004},root/'native')
    ports=verify_native(native)
    cross=match_patch_geometry(ports,[{'patch_tag':x['tag'],'center_lps_m':x['pressure_center_lps_m'],
           'outward_normal_lps':x['outward_normal_lps'],'area_m2':x['pressure_area_m2']} for x in report['ports']],
           reviewed=True,relation='adjacent_coupled_domain',position_tol_m=1e-8,area_relative_tol=.001,
           pairs=[{'native_node':2,'mesh_tag':1}])
    dump_json(root/'crosswalk.json',cross)
    # One native time-varying elastance chamber, two ideal valves and
    # compliant arterial/venous reservoirs. All pressures are low synthetic values.
    fixture={'schema':'eonmedimage.synthetic-native-0d1d3d','version':1,'reviewed':True,'nonoverlapping':True,
             'pressure_reference':'common_static_pressure_datum','period_s':period,'cycles':cycles,'phases':phases,
             'dt_s':period/phases,'max_0d_substep_s':.0005,
             'pump':{'reference_volume_m3':1e-5,'compliance_m3_pa':1e-8,'initial_pressure_pa':.3,
                     'active_to_passive_elastance_ratio':6.,'onset_s':.1,'rise_s':.15,'fall_s':.2},
             'arterial':{'reference_volume_m3':1e-5,'compliance_m3_pa':1e-8,'initial_pressure_pa':.5},
             'venous':{'reference_volume_m3':1e-5,'compliance_m3_pa':1e-8,'initial_pressure_pa':.25},
             'proximal_resistance_pa_s_m3':2e7,'distal_resistance_pa_s_m3':2e7,
             'mitral_resistance_pa_s_m3':1e7,'aortic_resistance_pa_s_m3':1e7,
             'max_global_inventory_drift_m3':1e-10,'periodic_relative':.001,'stable_comparisons_required':2,
             'native_fsi_manifest_sha256':digest(fixed/'manifest.json'),'native_1d_manifest_sha256':digest(native/'manifest.json'),
             'crosswalk_sha256':digest(root/'crosswalk.json'),
             'junctions':[[['0D',0],['1D',0]],[['1D',1],['3D',0]],[['3D',1],['0D',1]]],
             'scope':'active single-chamber low-pressure synthetic full-cap BE ring; not calibrated physiology'}
    if circumferential_support:
        fixture['circumferential_support']={'reviewed':True,'tag':14,'axis':0,'center_lps_m':[0.,0.,0.],
            'stiffness_pa_m':2000.,'damping_pa_s_m':100.,
            'max_abs_axial_rotation_rad':1e-5,
            'scope':'synthetic reviewed reference-circumferential foundation; not patient calibration'}
        fixture['scope']='active synthetic full-cap closed ring with explicit circumferential support'
    dump_json(root/'fixture.json',fixture)
    print('ACTIVE_FULL_ALE_CAPS',json.dumps(report['ports'],allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--cycles',type=int,default=3)
    parser.add_argument('--phases',type=int,default=128)
    parser.add_argument('--circumferential-support',action='store_true')
    a=parser.parse_args()
    setup(a.output.resolve(),a.cycles,a.phases,a.circumferential_support)
