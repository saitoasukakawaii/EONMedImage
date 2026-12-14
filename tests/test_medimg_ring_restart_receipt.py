import numpy as np
import pytest

from eonmedimage.exchange.low_dimensional_state import outer_payload
from eonmedimage.exchange.ring_restart_receipt import outer,fsi_descriptor,zero_seed_inventory


def test_outer_preserves_native_payload_bytes():
    payload=['CARDIO0D 1 "identity" \\ state ', 'CARDIO1D 1 "config\nnested" ', 'EONFSI 2 1 "path" ']
    p=np.array([.2275742104165231,.10655129328193237,.05078014322864181])
    t,q,raw=outer_payload(outer(.0125,p,payload))
    assert t==.0125 and raw==payload
    np.testing.assert_array_equal(p,q)


def descriptor(path="trial-7/checkpoint/generation_123"):
    return ('EONFSI 2 1 2 1 2 2 0.0125 0.00625 386 1 123 "'+path+'" 2 '
            '2 1 0.00625 0.0125 0.00625 0.5 0.001 0 0 0 0.01 0.01 '
            '2 2 0.00625 0.0125 0.00625 0.25 0.001 0 0 0 0.01 0.01 ')


def test_generation_name_only_may_differ():
    p,a=fsi_descriptor(descriptor())
    q,b=fsi_descriptor(descriptor("trial-9/checkpoint/generation_456"))
    assert p!=q and a==b and a["step"]==2 and a["time"]==.0125
    assert a["ports"][1]["pressure"]==.25


@pytest.mark.parametrize("bad",["../generation_123","/tmp/generation_123","trial-7/checkpoint/../generation_123"])
def test_unsafe_generation_paths_rejected(bad):
    with pytest.raises(ValueError,match="unsafe"):fsi_descriptor(descriptor(bad))


def test_fsi_wrong_exchange_or_topology_rejected():
    for bad in (descriptor().replace(" 2 1 2 1 2 "," 2 1 2 2 1 ",1),
                descriptor().replace("0.25 0.001 0 0 0","0.25 0.001 0 1 0"),
                descriptor()+"unexpected"):
        with pytest.raises(ValueError):fsi_descriptor(bad)


@pytest.mark.parametrize("pressure",[[0,1],[0,1,np.nan]])
def test_outer_requires_finite_complete_pressure(pressure):
    with pytest.raises(ValueError):outer(.0125,pressure,["a","b","c"])


def zero_seed_inputs():
    source={"time_s":.00625,"volume_m3":[0,0,2e-5,3e-5,4e-5]}
    endpoint={"time_s":.0125,"volume_m3":[0,0,2.1e-5,3e-5,4e-5]}
    receipt={"state":"ACCEPTED","source_unchanged":True,"rollback_exact":True,
             "trace_endpoint_exact":True,"start_s":.00625,"duration_s":.00625,
             "end_s":.0125,"native_inward_m3":[2e-6,-1e-6],
             "trace_inward_m3":[2e-6,-1e-6]}
    return source,endpoint,receipt


def test_zero_seed_inventory_uses_native_checkpoints_without_volume_receipt():
    source,endpoint,receipt=zero_seed_inputs()
    assert "volume_before_m3" not in receipt
    assert zero_seed_inventory(source,endpoint,receipt)==pytest.approx((9e-5,9.1e-5))


@pytest.mark.parametrize("failure",["inventory","trace","clock","rollback","invalid_storage"])
def test_zero_seed_inventory_rejects_inconsistent_evidence(failure):
    source,endpoint,receipt=zero_seed_inputs()
    if failure=="inventory":endpoint["volume_m3"][2]+=1e-6
    elif failure=="trace":receipt["trace_inward_m3"][0]+=1e-6
    elif failure=="clock":receipt["end_s"]+=.001
    elif failure=="rollback":receipt["rollback_exact"]=False
    else:source["volume_m3"][0]=1e-6
    with pytest.raises(ValueError):
        zero_seed_inventory(source,endpoint,receipt)
