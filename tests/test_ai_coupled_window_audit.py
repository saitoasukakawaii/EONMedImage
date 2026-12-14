import copy
import pytest
from eonmedimage.ai_pipeline import coupled_window_audit as c


def fixture():
    names=("0D","1D","3D")
    domains={k:{"dimension":k,"ports":[{"index":0,"tag":1,"native_volume_sign":1},
                                     {"index":1,"tag":2,"native_volume_sign":-1}]} for k in names}
    junctions=[{"name":f"J{i}","ports":[[k,0],[names[(i+1)%3],1]]} for i,k in enumerate(names)]
    exchange={"schema":"eonmedimage.ai.coupling-exchange.v1","upstream_revision":c.UPSTREAM,
              "state":"PORT_MAP_ONLY_NOT_COUPLED","volume_convention":"positive_into_domain",
              "units":{"pressure":"Pa","integrated_volume":"m3","time":"s"},
              "pressure_reference":"common-gauge","domains":domains,"junctions":junctions,"3d_tags":[1,2]}
    p={"pressure_reference":"common-gauge","ledger_convention":"native_signed","windows":2,
       "start_s":0.,"dt_s":.01,"clock_atol_s":1e-10,"min_domain_exchange_m3":1e-10,
       "gates":{"abs_volume_m3":1e-13,"abs_pressure_pa":1e-8,"abs_work_j":1e-12,
                "relative":1e-8,"storage_abs_m3":1e-13,"storage_relative":.01}}
    rows=[]
    for t in range(2):
        row={"t0":t*.01,"t1":(t+1)*.01,"domains":{}}
        for i,k in enumerate(names):
            a=100.*(i+1); b=100.*(((i-1)%3)+1); v=1e-9
            row["domains"][k]={"volume_before_m3":1e-6,"volume_after_m3":1e-6,"ports":[
               {"id":0,"pressure_pa":a,"native_volume_m3":v,"native_work_j":a*v},
               {"id":1,"pressure_pa":b,"native_volume_m3":v,"native_work_j":b*v}]}
        rows.append(row)
    return rows,exchange,p


def test_signed_three_domain_windows_and_already_inward_equivalence():
    rows,e,p=fixture()
    r=c.evaluate(rows,e,p)
    assert r["passed"] and r["ledger_audit"]["windows"]==2
    assert all(v["signed_volume_residual_m3"]==0 for v in r["junction_cumulative"].values())
    normalized,_=c.normalize(rows,e,p)
    assert c.evaluate(normalized,e,{**p,"ledger_convention":"positive_into_domain"})==r


def test_wrong_sign_pressure_work_and_missing_clock_rejected():
    rows,e,p=fixture()
    bad=copy.deepcopy(rows)
    bad[0]["domains"]["1D"]["ports"][1]["native_volume_m3"]*=-1
    r=c.evaluate(bad,e,p)
    assert not r["passed"] and r["ledger_audit"]["failures"]
    bad=copy.deepcopy(rows); bad[1]["t1"]+=.01
    with pytest.raises(ValueError,match="grid"): c.evaluate(bad,e,p)
    with pytest.raises(ValueError,match="count"): c.evaluate(rows[:1],e,p)
    bad=copy.deepcopy(rows); bad[0]["domains"]["3D"]["ports"][0]["pressure_pa"]+=10
    assert not c.evaluate(bad,e,p)["passed"]
    assert not c.evaluate(rows,e,{**p,"min_domain_exchange_m3":1e-8})["passed"]
