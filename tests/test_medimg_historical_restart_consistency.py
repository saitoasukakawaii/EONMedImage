import copy
import math

import pytest

from eonmedimage.exchange.historical_restart_consistency import audit_frozen_history

RING=[[["0D",0],["1D",0]],[["1D",1],["3D",0]],[["3D",1],["0D",1]]]
PRESSURE={"0D":[100.,300.],"1D":[100.,200.],"3D":[200.,300.]}


def window(t0,t1,start,flux):
    domains={}
    for d,values in flux.items():
        domains[d]={"volume_before_m3":start[d],
                    "volume_after_m3":math.fsum([start[d],*values]),
                    "ports":[{"id":i,"inward_volume_m3":v,
                              "pressure_pa":PRESSURE[d][i],
                              "inward_work_j":PRESSURE[d][i]*v}
                             for i,v in enumerate(values)]}
    return {"t0":t0,"t1":t1,"domains":domains}


def history():
    flux={"0D":[-2e-8,3e-8],"1D":[2e-8,-4e-8],"3D":[4e-8,-3e-8]}
    first=window(0.,.25,{"0D":3e-5,"1D":2e-5,"3D":1e-5},flux)
    next_={d:x["volume_after_m3"] for d,x in first["domains"].items()}
    next_["0D"]+=2e-12  # Historical continuity error within the original gate.
    second=window(.25,.5,next_,flux)
    source={d:x["volume_after_m3"] for d,x in second["domains"].items()}
    return [first,second],source


def test_history_decomposition_and_candidate_delta_preserve_raw_records():
    records,source=history()
    old=copy.deepcopy(records)
    candidate={**source,"0D":math.nextafter(source["0D"],math.inf)}
    result=audit_frozen_history(records,RING,.5,source,{"arm":candidate})
    assert records==old
    h=result["historical_domains"]["0D"]
    assert h["sum_interwindow_inventory_gaps_m3"]==pytest.approx(2e-12,abs=1e-20)
    assert h["native_cumulative_residual_m3"]==pytest.approx(2e-12,abs=1e-19)
    assert abs(h["decomposition_roundoff_m3"])<1e-20
    assert h["port_inward_volume_m3"]==[-4e-8,6e-8]
    assert h["port_inward_pressure_work_j"]==pytest.approx([-4e-6,18e-6])
    for j in result["historical_junctions"].values():
        assert j["integrated_inward_sum_m3"]==0.
        assert j["integrated_pressure_work_sum_j"]==0.
    row=result["cases"]["arm"]["domains"]["0D"]
    assert row["counterfactual_cumulative_residual_m3"]==math.fsum([
        h["source_cumulative_residual_m3"],candidate["0D"]-source["0D"]])
    assert result["accepted_ledger"]["passed"]
    assert result["history_rewritten"] is False
    assert result["native_coupled_restart_qualified"] is False


def test_source_binding_defect_is_not_a_perturbation():
    records,source=history()
    source["3D"]+=1e-13
    result=audit_frozen_history(records,RING,.5,source,{"same":source})
    h=result["historical_domains"]["3D"]
    c=result["cases"]["same"]["domains"]["3D"]
    assert h["source_binding_error_m3"]==pytest.approx(1e-13,abs=1e-20)
    assert c["change_from_source_m3"]==0.
    assert c["counterfactual_cumulative_residual_m3"]==h["source_cumulative_residual_m3"]
    assert result["cases"]["same"]["candidate_history_reconstructed"] is False


def test_cross_domain_transfer_cannot_be_hidden_in_global_balance():
    records,source=history()
    candidate={**source,"0D":source["0D"]+1e-10,"1D":source["1D"]-1e-10}
    with pytest.raises(ValueError,match="separate domain inventory"):
        audit_frozen_history(records,RING,.5,source,{"transfer":candidate})


def test_reject_tampered_accepted_ledger():
    records,source=history()
    records[0]["domains"]["0D"]["ports"][0]["inward_work_j"]+=1e-6
    with pytest.raises(ValueError,match="original accepted ledger"):
        audit_frozen_history(records,RING,.5,source,{"arm":source})


def test_reject_unbound_source_clock_and_topology():
    records,source=history()
    with pytest.raises(ValueError,match="endpoint mismatch"):
        audit_frozen_history(records,RING,1.,source,{"arm":source})
    with pytest.raises(ValueError,match="wrong reviewed history ring"):
        audit_frozen_history(records,RING[:2],.5,source,{"arm":source})
    source["0D"]+=1e-10
    with pytest.raises(ValueError,match="accepted physical inventory"):
        audit_frozen_history(records,RING,.5,source,{"arm":source})
