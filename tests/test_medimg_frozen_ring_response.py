import math

import numpy as np
import pytest

from eonmedimage.exchange.frozen_ring_response import (
    ElasticFace, face_from_observation, linearize_frozen_ring,
)


def faces():
    return (ElasticFace(True, 1., 8., 1., 3., 1., .25),
            ElasticFace(False, 1., 8., 1., 3., 1., .25))


@pytest.mark.parametrize("index", [0,1])
def test_pressure_derivative_against_centered_difference(index):
    f=faces()[index]
    for p in (2.8,3.,3.2):
        a=f.evaluate(p)
        h=1e-5
        fd=(f.evaluate(p+h)["inward_flow_m3_s"]-
            f.evaluate(p-h)["inward_flow_m3_s"])/(2*h)
        assert a["d_inward_flow_dp_m3_s_pa"]==pytest.approx(fd,rel=1e-9)
        assert a["d_inward_flow_dp_m3_s_pa"]>0.


@pytest.mark.parametrize("index",[0,1])
def test_open_subcritical_pressure_interval(index):
    f=faces()[index]
    lo,hi=f.pressure_interval()
    assert lo<3.<hi
    for p in (lo,hi,lo-1.,hi+1.,math.nan):
        with pytest.raises(ValueError,match="subcritical branch"):
            f.evaluate(p)
    assert f.evaluate((lo+hi)/2)["mach"]<1.


def evaluate(p,ps,cap):
    return linearize_frozen_ring(p,ps,[.1,.2,.4],[2.,4.],faces(),cap)


def test_ring_signs_and_zero_residual_at_manufactured_state():
    r=evaluate([3.,3.,3.],[6.,3.5,2.],[-.25,.25])
    np.testing.assert_allclose(r["inward_sum_m3_s"],0.,atol=1e-15)
    assert r["inward_flow_m3_s"]=={"0D":[-.25,.25],"1D":[.25,-.25],"3D":[.25,-.25]}
    assert not r["three_dimensional_pressure_response_evaluated"]
    assert not r["coupled_pressure_equilibrium_solved"]
    assert not r["native_coupled_restart_qualified"]


def test_all_partial_jacobian_columns():
    p=np.array([3.1,2.9,3.2]);ps=np.array([5.,3.5,2.]);cap=np.array([-.3,.2])
    C=np.array([.1,.2,.4]);h=1e-5
    r=evaluate(p,ps,cap)
    for label,n in (("d_residual_dp_m3_s_pa",3),("d_residual_d_storage_s_inv",3),
                    ("d_residual_d_3d_outward_flow",2)):
        cols=[]
        for i in range(n):
            e=np.eye(n)[i]*h
            if label=="d_residual_dp_m3_s_pa":
                plus,minus=evaluate(p+e,ps,cap),evaluate(p-e,ps,cap)
            elif label=="d_residual_d_storage_s_inv":
                plus,minus=evaluate(p,ps+e/C,cap),evaluate(p,ps-e/C,cap)
            else:
                plus,minus=evaluate(p,ps,cap+e),evaluate(p,ps,cap-e)
            cols.append((np.array(plus["inward_sum_m3_s"])-minus["inward_sum_m3_s"])/(2*h))
        np.testing.assert_allclose(r[label],np.array(cols).T,rtol=1e-9,atol=1e-10)


def test_observation_adapter_binds_flow_and_tangent():
    f=faces()[0];r=f.evaluate(3.)
    sample={"node":1,"end":"inlet","face_reference_area_m2":1.,"face_beta_pa":8.,
            "density_kg_m3":1.,"external_pressure_pa":1.,"diastolic_pressure_pa":2.,
            "interior_area_m2":1.,"interior_axial_flow_m3_s":.25,"pressure_pa":3.,
            "outward_flow_m3_s":-r["inward_flow_m3_s"],
            "dp_doutflow_pa_s_m3":-1./r["d_inward_flow_dp_m3_s_pa"]}
    assert face_from_observation(sample,inlet=True)==f
    for key in ("outward_flow_m3_s","dp_doutflow_pa_s_m3"):
        with pytest.raises(ValueError,match="differs"):
            face_from_observation({**sample,key:sample[key]*1.01},inlet=True)
    with pytest.raises(ValueError,match="identity"):
        face_from_observation(sample,inlet=False)


def test_invalid_physical_inputs_fail_closed():
    with pytest.raises(ValueError,match="elastic face operands"):
        ElasticFace(True,0.,8.,1.,3.,1.,.25)
    with pytest.raises(ValueError,match="interior face"):
        ElasticFace(True,1.,8.,1.,3.,1.,3.)
    with pytest.raises(ValueError,match="positive storage"):
        linearize_frozen_ring([3.]*3,[3.]*3,[1.,0.,1.],[2.,4.],faces(),[0.,0.])
    with pytest.raises(ValueError,match="ordered"):
        linearize_frozen_ring([3.]*3,[3.]*3,[1.]*3,[2.,4.],faces()[::-1],[0.,0.])
