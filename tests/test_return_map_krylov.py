"""Manufactured linear/nonlinear action tests; no native orbit inference."""
import numpy as np
import pytest

from eonmedimage.exchange.return_map_krylov import arnoldi,centered_action,paired_action


def test_real_nonnormal_complete_space_and_fresh_residuals():
    A=np.array([[.2,4.,0.],[0.,.8,2.],[0.,0.,1.2]])
    r=arnoldi(lambda v:A@v,[1.,2.,3.],basis_size=3,max_actions=9,
              ritz_count=3,residual_rtol=1e-10)
    assert r["basis_dimension"]==3
    assert r["basis_orthogonality_frobenius"]<1e-12
    assert r["requested_ritz_residuals_passed"]
    assert r["full_dimension_explored"]
    np.testing.assert_allclose([x["real"] for x in r["ritz_pairs"]],[1.2,.8,.2],atol=1e-12)
    assert not r["full_native_floquet_qualified"]


def test_complex_ritz_pair_is_checked_with_real_action_calls():
    A=np.array([[.5,-1.],[1.,.5]])
    calls=[]
    def action(v):
        assert not np.iscomplexobj(v)
        assert np.linalg.norm(v)==pytest.approx(1.)
        calls.append(v.copy())
        return A@v
    r=arnoldi(action,[1.,0.],basis_size=2,max_actions=6,ritz_count=2,residual_rtol=1e-12)
    assert len(calls)==r["action_calls"]==6
    assert r["requested_ritz_residuals_passed"]
    assert {round(p["imag"],12) for p in r["ritz_pairs"]}=={-1.,1.}
    assert all(p["modulus"]==pytest.approx(np.sqrt(1.25)) for p in r["ritz_pairs"])


def test_breakdown_is_not_unobserved_mode_certificate():
    A=np.diag([.5,2.,3.])
    r=arnoldi(lambda v:A@v,[1.,0.,0.],basis_size=3,max_actions=5,ritz_count=1,residual_rtol=1e-12)
    assert r["stop_reason"]=="NUMERICAL_BREAKDOWN"
    assert r["basis_dimension"]==1
    assert r["ritz_pairs"][0]["real"]==.5
    assert r["requested_ritz_residuals_passed"]
    assert not r["full_dimension_explored"] and not r["full_native_floquet_qualified"]


def test_budget_missing_fresh_checks_are_not_passed():
    A=np.array([[.5,-1.],[1.,.5]])
    r=arnoldi(lambda v:A@v,[1.,0.],basis_size=2,max_actions=2,ritz_count=2,residual_rtol=1e-12)
    assert r["action_calls"]==2
    assert not r["requested_ritz_residuals_passed"]
    assert all(x["residual_passed"] is None for x in r["ritz_pairs"])


def test_unit_scaled_two_amplitude_central_derivative():
    A=np.array([[.5,3.],[-2.,.8]])
    x=np.array([2.,.01]);s=np.array([10.,.02]);v=np.array([.6,.8])
    r=centered_action(lambda z:A@z,x,v,s,1e-4)
    want=(A@(s*v))/s
    np.testing.assert_allclose(r.half,want,rtol=1e-8)
    assert r.relative_disagreement<1e-8
    r=arnoldi(lambda q:centered_action(lambda z:A@z,x,q,s,1e-4),v,
              basis_size=2,max_actions=6,ritz_count=2,residual_rtol=1e-7,
              paired_rtol=1e-7)
    assert r["paired_actions_observed"]
    assert r["paired_gate_passed"] and r["requested_ritz_residuals_passed"]


def test_nonlinear_amplitude_disagreement_is_exposed():
    x=np.zeros(2);s=np.ones(2);v=np.array([1.,0.])
    def nonlinear(z):return z+10*z**3
    r=centered_action(nonlinear,x,v,s,.1)
    assert r.disagreement_l2==pytest.approx(.075)
    result=arnoldi(lambda q:centered_action(nonlinear,x,q,s,.1),v,
                   basis_size=2,max_actions=4,ritz_count=1,residual_rtol=1e-12,
                   paired_rtol=.001)
    assert result["requested_ritz_residuals_passed"]
    assert not result["paired_gate_passed"]


def test_zero_map_and_bad_shapes():
    r=arnoldi(lambda v:np.zeros_like(v),[1.,2.],basis_size=2,max_actions=4,
              ritz_count=1,residual_rtol=1e-10,residual_atol=1e-12)
    assert r["ritz_pairs"][0]["modulus"]==0.
    assert r["requested_ritz_residuals_passed"]
    with pytest.raises(ValueError,match="fixed dimension"):
        arnoldi(lambda v:[1.,2.,3.],[1.,2.],basis_size=2,max_actions=4,ritz_count=1,residual_rtol=1e-8)
    with pytest.raises(ValueError,match="representable"):
        centered_action(lambda z:z,[1e30,1e30],[1.,0.],[1.,1.],1e-8)
    with pytest.raises(ValueError,match="unit direction"):
        paired_action([2.,0.],.1,*([np.zeros(2)]*5),np.ones(2))
