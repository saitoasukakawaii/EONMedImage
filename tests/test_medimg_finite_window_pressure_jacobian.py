import copy

import numpy as np
import pytest

from eonmedimage.exchange.finite_window_pressure_jacobian import (
    AMPS, PORT_MAP, paired_screen, assemble_ring)


P=np.array([1000.,2000.])
J=np.array([[2e-8,-1e-8],[-3e-8,4e-8]])


def samples(p=P,j=J,budget=1e-15,nonlinear=None):
    q0=np.array([1e-7,-2e-7])
    result={}
    for k,delta in AMPS.items():
        command=p+np.asarray(delta)
        d=command-p
        q=q0+j@d
        if nonlinear is not None:
            q+=nonlinear(d)
        result[k]={"pressure_pa":command.tolist(),
                   "mean_inward_flow_m3_s":q.tolist(),
                   "comparison_budget_m3_s":[budget,budget]}
    return result


def screen(data,p=P):
    return paired_screen(data,p,absolute_tolerance=1e-12,relative_tolerance=.05)


def test_linear_response_and_actual_pressure_spacing():
    result=screen(samples())
    assert result["screen_passed"]
    np.testing.assert_allclose(result["qualified_mean_flow_jacobian"],J,rtol=1e-10)
    assert not result["instantaneous_jacobian_qualified"]
    assert not result["native_dae_qualified"]


def test_nonlinear_cross_entry_is_not_hidden_by_large_diagonal():
    j=np.diag([1e-6,1e-6])
    data=samples(j=j,nonlinear=lambda d:np.array([.001*d[1]**3,0.]))
    result=screen(data)
    assert result["entry_pass"][0][0]
    assert not result["entry_pass"][0][1]
    assert not result["screen_passed"]
    assert result["qualified_mean_flow_jacobian"] is None


def test_noise_budget_blocks_even_agreeing_columns():
    result=screen(samples(budget=1e-9))
    assert not result["screen_passed"]
    assert result["qualified_mean_flow_jacobian"] is None


def test_unresolved_zero_column_and_rejected_arm():
    result=screen(samples(j=np.diag([1e-8,0.])))
    assert result["column_resolved"]==[True,False]
    assert not result["screen_passed"]
    data=samples()
    data["p0_minus_half"]=None
    result=screen(data)
    assert result["rejected_arms"]==["p0_minus_half"]
    assert result["qualified_mean_flow_jacobian"] is None


@pytest.mark.parametrize("key,value",[
    ("pressure_pa",[0.,0.]),
    ("mean_inward_flow_m3_s",[float("nan"),0.]),
    ("comparison_budget_m3_s",[-1.,0.])])
def test_malformed_sample(key,value):
    data=samples()
    data["base"][key]=value
    with pytest.raises(ValueError):
        screen(data)


def test_unrepresentable_pressure_increment():
    p=np.array([1e16,2e16])
    with pytest.raises(ValueError,match="resolution"):
        screen(samples(p),p)


def ring():
    p=np.array([1000.,2000.,3000.])
    records={}
    for n,(domain,ix) in enumerate(PORT_MAP.items(),1):
        local=p[list(ix)]
        records[domain]={"domain":domain,"time_level":"finite_window_mean",
                         "flow_orientation":"inward_positive",
                         "source_outer_sha256":"a"*64,"source_generation_sha256":"b"*64,
                         "start_s":.00625,"duration_s":.00625,
                         "held_pressure_pa":local.tolist(),
                         "screen":screen(samples(local,n*J),local)}
    return records,p


def test_ring_cross_terms_and_volume_conversion():
    records,p=ring()
    result=assemble_ring(records,p)
    expected=np.array([[6.,-2.,-1.],[-6.,17.,-3.],[-3.,-9.,16.]])*1e-8
    np.testing.assert_allclose(result["mean_flow_jacobian_m3_s_pa"],expected,rtol=1e-10)
    np.testing.assert_allclose(result["volume_jacobian_m3_pa"],.00625*expected,rtol=1e-10)
    np.testing.assert_allclose(result["mean_flow_residual_m3_s"],[2e-7,-1e-7,-4e-7])
    assert result["end_s"]==.0125
    assert not result["native_coupled_restart_qualified"]


@pytest.mark.parametrize("key,value",[
    ("time_level","instantaneous"),("flow_orientation","outward_positive"),
    ("start_s",.0125),("duration_s",.003125),
    ("source_outer_sha256","c"*64),("source_generation_sha256","d"*64),
    ("held_pressure_pa",[0.,0.])])
def test_assembly_rejects_mixed_identity(key,value):
    records,p=ring()
    records["3D"][key]=value
    with pytest.raises(ValueError):
        assemble_ring(records,p)


def test_assembly_rejects_unscreened_response():
    records,p=ring()
    records["1D"]["screen"]["screen_passed"]=False
    with pytest.raises(ValueError,match="unqualified"):
        assemble_ring(records,p)
