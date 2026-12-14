import copy
import math

import pytest

from eonmedimage.exchange.interface_flow_diagnostics import (
    compare_endpoints, endpoint_diagnostics, historical_window,
    signed_flows, verify_ring,
)

RING = [[["0D",0],["1D",0]],[["1D",1],["3D",0]],[["3D",1],["0D",1]]]


def test_inward_signs_and_time_levels():
    report = endpoint_diagnostics([2.,3.,4.,5.], [2.,4.,3.],
                                  [1.,1.,5.,7.,1.,0.], [-3.,3.])
    assert report["signed_inward_flows"] == {
        "0D_instantaneous_m3_s":[-2.,3.],
        "1D_adjacent_cell_proxy_m3_s":[2.,-3.],
        "1D_historical_star_m3_s":[5.,-7.],
        "3D_instantaneous_cap_m3_s":[3.,-3.],
    }
    j = report["junctions"]
    assert j["0D_to_1D"]["instantaneous_inward_sum_m3_s"] is None
    assert j["0D_to_1D"]["adjacent_cell_proxy_sum_m3_s"] == 0.
    assert j["0D_to_1D"]["historical_star_mixed_time_sum_m3_s"] == 3.
    assert j["1D_to_3D"]["historical_star_mixed_time_sum_m3_s"] == -4.
    assert j["3D_to_0D"]["instantaneous_observable"] is True
    assert j["3D_to_0D"]["instantaneous_inward_sum_m3_s"] == 0.
    assert not report["instantaneous_1d_terminal_flux_reconstructed"]
    assert not report["native_coupled_restart_qualified"]


def test_candidate_delta_does_not_relabel_source_mismatch():
    base = endpoint_diagnostics([2.,3.,4.,5.], [2.,4.,3.],
                                [1.,1.,5.,7.,1.,0.], [-3.,3.])
    arm = endpoint_diagnostics([2.5,2.75,4.,5.], [2.,99.,3.],
                               [1.,1.,5.,7.,1.,0.], [-3.,3.])
    delta = compare_endpoints(base,arm)
    assert delta["0D_to_1D"]["adjacent_cell_proxy_sum_m3_s"] == -.5
    assert delta["0D_to_1D"]["historical_star_mixed_time_sum_m3_s"] == -.5
    assert delta["0D_to_1D"]["instantaneous_inward_sum_m3_s"] is None
    assert delta["1D_to_3D"]["adjacent_cell_proxy_sum_m3_s"] == 0.
    assert delta["3D_to_0D"]["instantaneous_inward_sum_m3_s"] == -.25


def row(t0,t1,vol):
    return {"t0":t0,"t1":t1,"domains":{
        d:{"ports":[{"id":i,"inward_volume_m3":v} for i,v in enumerate(q)]}
        for d,q in vol.items()}}


def test_history_is_integrated_not_endpoint_flow():
    v = {"0D":[-2.,3.],"1D":[2.,-3.],"3D":[3.,-3.]}
    w = {"0D":[-4.,6.],"1D":[5.,-6.],"3D":[6.,-6.]}
    h = historical_window([row(0.,.25,v),row(.25,.5,w)],RING,.5)
    assert h["windows"] == 2
    assert h["inward_volume_m3"]["0D"] == [-6.,9.]
    assert h["junctions"]["0D_to_1D"] == {
        "integrated_inward_sum_m3":1.,
        "window_mean_inward_sum_m3_s":2.}
    assert h["junctions"]["3D_to_0D"]["integrated_inward_sum_m3"] == 0.


def test_reversed_ring_pair_order_allowed_but_wrong_ring_rejected():
    verify_ring([list(reversed(g)) for g in reversed(RING)])
    bad = copy.deepcopy(RING)
    bad[1][1] = ["3D",1]
    with pytest.raises(ValueError,match="topology"):
        verify_ring(bad)


@pytest.mark.parametrize("bad_star", [[1.,1.,0.],[1.,0.,0.,0.,1.,0.],
                                      [1.,1.,math.nan,0.,1.,0.]])
def test_invalid_historical_stars(bad_star):
    with pytest.raises(ValueError):
        signed_flows([0.]*4,[0.,0.],bad_star,[0.,0.])


def test_history_rejects_noncontiguous_or_duplicate_ports():
    v = {"0D":[-2.,3.],"1D":[2.,-3.],"3D":[3.,-3.]}
    with pytest.raises(ValueError,match="noncontiguous"):
        historical_window([row(0.,.2,v),row(.3,.5,v)],RING,.5)
    bad = row(0.,.5,v)
    bad["domains"]["0D"]["ports"][1]["id"] = 0
    with pytest.raises(ValueError,match="duplicate"):
        historical_window([bad],RING,.5)
    with pytest.raises(ValueError,match="endpoint"):
        historical_window([row(0.,.5,v)],RING,1.)
