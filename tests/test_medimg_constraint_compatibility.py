"""Manufactured rank, compatibility and obstruction regressions."""
import numpy as np
import pytest

from eonmedimage.exchange.ale_kinematic_projection import minimum_metric_correction, with_geometry
from eonmedimage.exchange.constraint_compatibility import (
    diagnose_constraints, diagnose_cap_constraints)
from test_medimg_cap_flux_projection import prism


@pytest.mark.parametrize("weights", [[1.,1.],[1e-9,1e9]])
def test_incompatible_duplicate_rows_have_left_null_witness(weights):
    a = np.array([[1.,0.],[1.,0.]])*np.asarray(weights)[:,None]
    b = np.array([1.,2.])*weights
    m = np.diag([4.,9.])
    report = diagnose_constraints(a,b,m,["cell","cap"])
    assert report["state"] == "INCOMPATIBLE_RANGE"
    assert report["rank"] == report["left_nullity"] == 1
    witness = report["witness"]
    assert witness["is_numerical_witness"]
    C = np.linalg.solve(np.linalg.cholesky(m), a.T).T
    scale = np.linalg.norm(C,axis=1)
    C /= scale[:,None]
    y = np.asarray(witness["scaled_row_weights"])
    np.testing.assert_allclose(C.T@y, 0., atol=1e-14)
    assert y@(b/scale) == pytest.approx(report["orthogonal_range_defect_l2"])
    with pytest.raises(ValueError,match="incompatible velocity constraints"):
        minimum_metric_correction(a,b,m)


def test_compatible_redundant_and_tall_system():
    a = np.array([[1.,2.],[2.,4.],[0.,1.],[0.,0.]])
    b = a@np.array([.4,.7])
    m = np.array([[2.,.3],[.3,4.]])
    report = diagnose_constraints(a,b,m,["a","b","c","zero"])
    assert report["state"] == "COMPATIBLE"
    assert report["rank"] == 2
    assert report["left_nullity"] == 2
    assert report["active_left_nullity"] == 1
    assert report["zero_rows"] == ["zero"]
    assert report["witness"] is None
    x,_ = minimum_metric_correction(a,b,m)
    np.testing.assert_allclose(a@x,b,rtol=1e-12)


def test_zero_row_is_exact_incompatibility():
    a = np.array([[1.,0.],[0.,0.]])
    b = [0.,1e-25]
    report = diagnose_constraints(a,b,np.eye(2),["cell","cap"])
    assert report["state"] == "INCOMPATIBLE_ZERO_ROW"
    assert report["incompatible_zero_rows"] == [{"row":"cap","target":1e-25}]
    with pytest.raises(ValueError,match="incompatible zero constraint row"):
        minimum_metric_correction(a,b,np.eye(2))
    all_zero = diagnose_constraints(np.zeros((3,2)),np.zeros(3),np.eye(2),["a","b","c"])
    assert all_zero["state"] == "COMPATIBLE"
    assert all_zero["rank"] == 0


def test_ambiguous_rank_is_not_certified():
    a = np.array([[1.,0.],[1.,2e-11]])
    report = diagnose_constraints(a,[1.,1.],np.eye(2),["a","b"])
    assert report["state"] == "AMBIGUOUS_RANK"
    assert report["witness"] is None
    with pytest.raises(ValueError,match="ambiguous constraint rank"):
        minimum_metric_correction(a,[1.,1.],np.eye(2))


def test_invalid_metrics_and_labels_rejected():
    a = np.eye(2)
    for metric in (np.array([[1.,2.],[0.,1.]]), np.diag([1.,-1.]), np.diag([1.,np.nan])):
        with pytest.raises(ValueError,match="metric"):
            diagnose_constraints(a,[0.,0.],metric,["a","b"])
    with pytest.raises(ValueError,match="labels"):
        diagnose_constraints(a,[0.,0.],a,["a","a"])


def test_manufactured_cap_stretch_matches_accepted_projection():
    chart,a,d = prism()
    q = np.array([.2*chart.points[node,1] if component==1 else 0.
                  for _,node,component in chart.geometry_keys])
    na,nd = with_geometry(chart,a,d,q)
    before = na.copy(),nd.copy()
    report = diagnose_cap_constraints(chart,a,d,na,nd,1060.,1100.)
    assert report["state"] == "COMPATIBLE"
    assert report["cell_rows"] == len(chart.fluid)
    assert report["cap_tags"] == [1,2]
    assert report["active_rows"][-1]["row"] == "outward_cap_flux:2"
    assert report["native_dae_qualified"] is False
    np.testing.assert_array_equal(na,before[0])
    np.testing.assert_array_equal(nd,before[1])
