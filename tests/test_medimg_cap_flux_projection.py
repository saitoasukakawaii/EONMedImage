"""Manufactured flux-integral and fixed-normal conflict tests."""
import numpy as np
import pytest

from eonmedimage.exchange.state_chart import StateChart
from eonmedimage.exchange.ale_kinematic_projection import (
    accepted_coordinates, cap_flux_audit, with_geometry, velocity_constraints)
from eonmedimage.exchange.cap_flux_projection import cap_flux_rows, recover_flux_velocity


def prism():
    points=np.array([[0.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                     [1.,0.,0.],[1.,1.,0.],[1.,0.,1.],
                     [0.,1.,1.],[1.,1.,1.]])
    fluid=np.array([[0,1,2,5],[0,1,4,5],[0,3,4,5]])
    solid=np.array([[1,2,6,7],[1,2,5,7],[1,4,5,7]])
    mf={(n,0) for n in range(6)}
    sf={(n,0) for n in (1,2,4,5,6,7)}
    chart=StateChart(points,fluid,solid,mf,sf,{1:np.array([[0,1,2]]),2:np.array([[3,4,5]])})
    a=np.zeros((len(points),10));d=np.zeros((len(points),3))
    a[[0,3],0]=2.
    a[sorted(chart.fluid_ids),3]=7.
    return chart,a,d


def test_cap_flux_rows_against_quadrature_and_winding():
    c,a,d=prism()
    v,_=accepted_coordinates(c,a,d)
    tags,F=cap_flux_rows(c,a,d)
    assert tags==(1,2)
    np.testing.assert_allclose(F@v,[-1/3,1/3],atol=1e-14)
    c.cap[1]=c.cap[1][:,::-1]
    _,reversed_rows=cap_flux_rows(c,a,d)
    np.testing.assert_array_equal(F,reversed_rows)


def test_zero_geometry_change_needs_no_correction():
    c,a,d=prism()
    out,report=recover_flux_velocity(c,a,d,a.copy(),d.copy(),1060.,1100.)
    np.testing.assert_array_equal(out,a)
    assert report["velocity_correction_l2_m_s"]==0.
    assert report["fixed_normal_flux_targets_compatible"]


def test_transverse_stretch_recovers_integral_not_nodal_normal_velocity():
    c,a,d=prism()
    q=np.array([.2*c.points[node,1] if component==1 else 0.
                for _,node,component in c.geometry_keys])
    na,nd=with_geometry(c,a,d,q)
    before=cap_flux_audit(c,a,d,na,nd)
    assert before["ports"]["1"]["geometry_only_outward_flux_m3_s"]==pytest.approx(-.4)
    out,report=recover_flux_velocity(c,a,d,na,nd,1060.,1100.)
    assert not report["fixed_normal_flux_targets_compatible"]
    assert report["cap_normal_velocity_change_l2_m_s"]>0.
    for p in report["cap_flux_audit"]["ports"].values():
        assert p["repaired_outward_flux_m3_s"]==pytest.approx(p["accepted_outward_flux_m3_s"],abs=1e-12)
    v,_=accepted_coordinates(c,a,d);w,_=accepted_coordinates(c,out,nd)
    A0,_=velocity_constraints(c,a,d);A1,_=velocity_constraints(c,out,nd)
    np.testing.assert_allclose(A1@w,A0@v,atol=1e-12)
    np.testing.assert_array_equal(out[:,3:7],na[:,3:7])
    np.testing.assert_array_equal(out[sorted(c.shared),:3],out[sorted(c.shared),7:10])
    # Old and new source arrays are not mutated.
    np.testing.assert_array_equal(a[[0,3],0],[2.,2.])
    np.testing.assert_array_equal(na[[0,3],0],[2.,2.])


def test_reject_velocity_changed_before_geometry_recovery():
    c,a,d=prism();changed=a.copy();changed[0,0]+=1
    with pytest.raises(ValueError,match="already changed velocity"):
        recover_flux_velocity(c,a,d,changed,d,1060.,1100.)


@pytest.mark.parametrize("velocity_scale", [1e-9, 1., 1e9])
def test_projection_roundoff_scale_preserves_strict_zero_row_check(velocity_scale):
    from eonmedimage.exchange.cap_flux_projection import _check, _projection_roundoff

    rows = np.array([[2., 0.], [0., 0.]])
    delta = np.array([0., velocity_scale])
    budget = _projection_roundoff(rows, delta)
    assert budget[0] > 0. and budget[1] == 0.
    tiny_residual = np.array([np.finfo(float).eps*velocity_scale, 0.])
    _check(tiny_residual, np.zeros(2), np.abs(tiny_residual), 5e-9,
           "invalid projection", roundoff=budget)
    physical_defect = np.array([1e-6*velocity_scale, 0.])
    with pytest.raises(ValueError, match="invalid projection"):
        _check(physical_defect, np.zeros(2), np.abs(physical_defect), 5e-9,
               "invalid projection", roundoff=budget)
    with pytest.raises(ValueError, match="invalid projection"):
        _check(np.array([0., velocity_scale]), np.zeros(2), np.zeros(2), 5e-9,
               "invalid projection", roundoff=budget)
