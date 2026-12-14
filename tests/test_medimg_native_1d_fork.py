"""Manufactured independent 1D fork verification and wire-envelope tests."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from native_1d_fork.audit import audit_fork,split_adapter,wrap_adapter
from native_1d_fork.apply_overlay import replace_once


def sample():
    a=np.full(5,1e-4);q=np.full(5,2e-6);c=np.full(5,2.)
    dx=.01;v=float(np.sum(a*dx))
    source={"area_m2":a,"flow_m3_s":q,"time_s":.01,"dt_s":.001,
            "native_step":10,"label":"b0001","dx_m":dx,"volume_m3":v,
            "max_dt_s":.5*dx/2.02,"port_work_j":np.array([1e-8,-2e-8]),
            "raw_cache":{"velocity":q/a,"wave_speed":c,"pressure":np.ones(5),
                         "left_area_hat":a.copy(),"previous_area":np.array([])},
            "terminal_stars":np.array([a[0],a[-1],q[0],q[-1],2.02,0.])}
    actual=copy.deepcopy(source)
    actual["area_m2"][1]+=1e-7;actual["area_m2"][2]-=1e-7
    A=actual["area_m2"];Q=actual["flow_m3_s"]
    actual["raw_cache"]["velocity"]=Q/A
    actual["raw_cache"]["wave_speed"]=c*(A/a)**.25
    actual["terminal_stars"][4]=max(np.abs(Q/A)+actual["raw_cache"]["wave_speed"])
    actual["max_dt_s"]=.5*dx/actual["terminal_stars"][4]
    cfg={"network":[{"vesselType":"artery"}],"solver":{"Ccfl":.5}}
    trial={"start_s":.01,"end_s":.0101,"volume_before_m3":v,"volume_after_m3":v-1e-10,
           "outward_volume_m3":1e-10,"volume_residual_m3":0.,"substeps":1,
           "rollback_exact":True,"native_restore_exact":True}
    return source,actual,A.copy(),Q.copy(),cfg,trial


def test_independent_cache_and_inventory():
    args=sample()
    result=audit_fork(*args)
    assert result["native_roundtrip_and_trial_rollback_exact"]
    assert abs(result["trial_inventory_residual_m3"])<1e-20


@pytest.mark.parametrize("kind",["velocity","wave_speed","pressure","terminal","limit","ledger","work","area"])
def test_reject_inconsistent_native_record(kind):
    source,actual,a,q,cfg,trial=sample()
    if kind in ("velocity","wave_speed","pressure"):actual["raw_cache"][kind][2]*=1.01
    elif kind=="terminal":actual["terminal_stars"][0]*=1.01
    elif kind=="limit":actual["max_dt_s"]*=1.01
    elif kind=="ledger":trial["outward_volume_m3"]*=2
    elif kind=="work":actual["port_work_j"][0]*=2
    else:actual["area_m2"][0]*=1.01
    with pytest.raises(ValueError):
        audit_fork(source,actual,a,q,cfg,trial)


def test_native_envelope_and_overlay_anchor():
    native='EON1D 1 "nested \\ wire" .01 '
    policy=[".5","10000","2","1e-8","-2e-8"]
    assert split_adapter(wrap_adapter(policy,native))==(policy,native)
    assert replace_once("ab","b","c")=="ac"
    with pytest.raises(ValueError):replace_once("bb","b","c")
    with pytest.raises(ValueError):replace_once("abc","x","c")
