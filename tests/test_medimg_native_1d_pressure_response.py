import copy
import math

import numpy as np
import pytest

from eonmedimage.exchange.native_1d_pressure_response import audit_window, port_flux


def manufactured():
    t,h,dx=.00625,.002,.004
    p=[.5,.5]
    a=np.full(5,.001)
    a0,beta,rho=.001,8000.,1000.
    limit=.002
    source={"time_s":t,"native_step":3,"max_dt_s":limit,"dx_m":dx,"label":"v",
            "area_m2":a.copy(),"volume_m3":math.fsum(a*dx)}
    rows=[];volumes=[]
    clock=t
    while clock<t+h:
        dt=min(t+h-clock,.5*limit)
        end=t+h if dt>=t+h-clock else clock+dt
        ports=[]
        for node,q in ((1,1e-5),(2,5e-6)):
            sign=-1 if node==1 else 1
            ports.append({"node":node,"interior_area_m2":a0,"interior_axial_flow_m3_s":q,
                "star_area_m2":a0,"star_axial_flow_m3_s":q,"face_reference_area_m2":a0,
                "beta_pa":beta,"rho_kg_m3":rho,"external_pressure_pa":0.,
                "diastolic_pressure_pa":.5,"native_outward_flow_m3_s":sign*q,
                "native_pressure_pa":.5})
        out=np.array([-1e-5,5e-6])
        volumes.append(dt*out)
        a=a.copy()
        a[2]-=dt*math.fsum(out)/dx
        rows.append({"start_s":clock,"end_s":end,"dt_s":dt,"next_limit_s":limit,
                     "end_area_m2":a.copy(),"ports":ports})
        clock=end
    out=np.array([math.fsum(x[j] for x in volumes) for j in range(2)])
    final={"time_s":clock,"native_step":3+len(rows),"max_dt_s":limit,"dx_m":dx,"label":"v",
           "area_m2":a.copy(),"volume_m3":math.fsum(a*dx),"dt_s":rows[-1]["dt_s"],
           "terminal_stars":np.array([a0,a0,1e-5,5e-6,1.,0.])}
    receipt={"state":"ACCEPTED","start_s":t,"end_s":clock,"duration_s":h,"pressure_pa":p,
             "substeps":len(rows),"source_unchanged":True,"endpoint_restore_exact":True,
             "source_restore_exact":True,"volume_before_m3":source["volume_m3"],
             "volume_after_m3":final["volume_m3"],"native_total_outward_m3":math.fsum(out),
             "native_volume_residual_m3":final["volume_m3"]-source["volume_m3"]+math.fsum(out),
             "native_ports":[{"node":j+1,"outward_m3":out[j],"mean_pressure_pa":p[j],
                              "outward_work_j":p[j]*out[j]} for j in range(2)]}
    return source,final,rows,receipt,p,h,out


def test_actual_substep_quadrature_and_orientation():
    s,f,rows,r,p,h,out=manufactured()
    result=audit_window(s,f,rows,r,p,h)
    np.testing.assert_allclose(result["independent_inward_volume_m3"],-out,rtol=1e-12)
    np.testing.assert_allclose(result["mean_inward_flow_m3_s"],-out/h,rtol=1e-12)
    assert result["mean_inward_flow_m3_s"][0]>0
    assert result["mean_inward_flow_m3_s"][1]<0
    assert abs(result["inventory_residual_m3"])<=result["inventory_budget_m3"]
    assert all(v>0 for v in result["comparison_budget_m3_s"])


def test_pressure_characteristic_nontrivial_area():
    _,_,rows,_,_,_,_=manufactured()
    port=copy.deepcopy(rows[0]["ports"][0])
    pressure=20.5
    ratio=1.+20./8000.
    a=.001*ratio**2
    c=math.sqrt(8000.*ratio/2000.)
    u=-.01+4*(2.-c)
    port.update(star_area_m2=a,star_axial_flow_m3_s=-a*u,
                native_outward_flow_m3_s=a*u,native_pressure_pa=pressure)
    q,scale,wall,params=port_flux(port,pressure,True)
    assert q==pytest.approx(a*u)
    assert wall==pytest.approx(pressure)
    assert scale>0 and params[0]==.001


@pytest.mark.parametrize("mutation",["clock","missing","star","pressure","inventory","final","flux","work","orientation","rollback"])
def test_invalid_native_receipts_fail_closed(mutation):
    s,f,rows,r,p,h,_=manufactured()
    if mutation=="clock":rows[0]["dt_s"]*=.9
    elif mutation=="missing":rows.pop()
    elif mutation=="star":rows[0]["ports"][0]["star_axial_flow_m3_s"]*=1.1
    elif mutation=="pressure":rows[0]["ports"][1]["native_pressure_pa"]+=.01
    elif mutation=="inventory":rows[0]["end_area_m2"][2]+=.00001
    elif mutation=="final":f["terminal_stars"][2]*=1.1
    elif mutation=="flux":r["native_ports"][1]["outward_m3"]*=1.1
    elif mutation=="work":r["native_ports"][1]["outward_work_j"]*=1.1
    elif mutation=="orientation":rows[0]["ports"].reverse()
    elif mutation=="rollback":r["source_restore_exact"]=False
    with pytest.raises(ValueError):
        audit_window(s,f,rows,r,p,h)
