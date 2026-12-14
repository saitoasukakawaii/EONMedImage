"""Manufactured pressure response and fail-closed arm tests."""
import numpy as np
import pytest

from eonmedimage.exchange.native_3d_pressure_response import ARMS, response


def test_linear_response_orientation_and_units():
    J=np.array([[2e-8,-1e-8],[-3e-8,4e-8]])
    base=np.array([1e-7,-2e-7])
    flows={name:base+J@np.array(dp) for name,dp in ARMS.items()}
    result=response(flows,.00625)
    assert result["response_available"]
    np.testing.assert_allclose(result["full_dq_dp_m3_s_pa"],J,rtol=1e-12)
    np.testing.assert_allclose(result["half_dq_dp_m3_s_pa"],J,rtol=1e-12)
    np.testing.assert_allclose(result["half_dvolume_dp_m3_pa"],.00625*J,rtol=1e-12)
    assert max(result["column_relative_disagreement"])<1e-12
    assert result["instantaneous_jacobian_qualified"] is False


def test_nonlinear_two_amplitude_even_and_odd_differences():
    def q(dp):
        x,y=dp
        return [x+x*x+x*x*x, y+2*y*y+2*y*y*y]
    result=response({k:q(dp) for k,dp in ARMS.items()},.1)
    assert result["full_dq_dp_m3_s_pa"][0][0]>result["half_dq_dp_m3_s_pa"][0][0]
    np.testing.assert_allclose(result["full_even_defect_m3_s"],
                               4*np.asarray(result["half_even_defect_m3_s"]),atol=1e-15)
    assert result["derivative_tolerance_qualified"] is False


def test_rejected_arm_never_publishes_partial_matrix():
    flows={k:[1e-7,-1e-7] for k in ARMS}
    flows["p1_minus"]=None
    result=response(flows,.01)
    assert result["rejected_arms"]==["p1_minus"]
    assert not result["response_available"]
    assert "full_dq_dp_m3_s_pa" not in result


def test_zero_columns_are_unresolved():
    result=response({k:[0.,0.] for k in ARMS},.01)
    assert result["column_relative_disagreement"]==[None,None]


@pytest.mark.parametrize("duration",[0.,-1.,float("nan")])
def test_invalid_duration(duration):
    with pytest.raises(ValueError,match="fixed-window"):
        response({k:[0.,0.] for k in ARMS},duration)


def test_invalid_arm_or_operand():
    with pytest.raises(ValueError):
        response({},.01)
    flows={k:[0.,0.] for k in ARMS}
    flows["base"]=[float("nan"),0.]
    with pytest.raises(ValueError,match="finite inward"):
        response(flows,.01)
