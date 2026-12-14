import numpy as np
import pytest

from eonmedimage.exchange.low_dimensional_state import outer_payload
from eonmedimage.exchange.ring_restart_receipt import outer,fsi_descriptor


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
