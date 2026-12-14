"""Manufactured independent ALE extension and kinematic correction tests."""
import numpy as np
import pytest

from eonmedimage.exchange.state_chart import StateChart,expand
from eonmedimage.exchange.ale_kinematic_projection import (
    accepted_coordinates,laplace_extension,with_geometry,volume_data,
    finite_volume_pair,minimum_metric_correction,recover_velocity,
    velocity_mass,velocity_constraints,cap_flux_audit)


def prism():
    points=np.array([[0.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                     [1.,0.,0.],[1.,1.,0.],[1.,0.,1.],
                     [0.,1.,1.],[1.,1.,1.]])
    fluid=np.array([[0,1,2,5],[0,1,4,5],[0,3,4,5]])
    solid=np.array([[1,2,6,7],[1,2,5,7],[1,4,5,7]])
    mf={(n,0) for n in range(6)}
    sf={(n,0) for n in (1,2,4,5,6,7)}
    caps={1:np.array([[0,1,2]]),2:np.array([[3,4,5]])}
    c=StateChart(points,fluid,solid,mf,sf,caps)
    return c,np.zeros((len(points),10)),np.zeros((len(points),3))


def test_harmonic_translation_and_solid_history_scatter():
    c,a,d=prism();ext=laplace_extension(c)
    assert len(ext.interior)>0 and len(ext.wall)>0
    z=np.array([float(c.geometry_keys[j][2]==1) for j in ext.wall])
    q=ext.extend(z)
    np.testing.assert_allclose(ext.free_residual(q),0,atol=1e-14)
    np.testing.assert_allclose(expand(c.md,q)[sorted(c.fluid_ids)],
                               np.tile([0.,1.,0.],(len(c.fluid_ids),1)),atol=1e-14)
    np.testing.assert_allclose(expand(c.sd,q)[sorted(c.solid_ids)],
                               np.tile([0.,1.,0.],(len(c.solid_ids),1)),atol=1e-14)
    na,nd=with_geometry(c,a,d,.1*q)
    assert volume_data(c,na,nd)["volume_m3"]==pytest.approx(.5)
    np.testing.assert_array_equal(na[:,3],a[:,3])
    assert np.count_nonzero(a)==0 and np.count_nonzero(d)==0


def test_finite_volume_pair_corrects_both_signs_and_preserves_ale():
    c,a,d=prism();ext=laplace_extension(c)
    z=np.cos(np.arange(len(ext.wall))*.37+.4)
    report,arms=finite_volume_pair(c,a,d,ext,z,.01)
    assert report["reference_volume_m3"]==pytest.approx(.5)
    assert abs(report["first_volume_variation_m2"])<1e-12
    assert set(arms)=={"plus","minus"}
    for key,(na,nd,q) in arms.items():
        r=report["pairs"][key]
        assert abs(r["corrected_volume_error_m3"])<=report["volume_tolerance_m3"]
        assert r["min_fluid_j"]>0 and r["min_solid_j"]>0
        assert r["correction_fraction"]<=.25
        assert r["relative_ale_increment_residual"]<1e-10
        assert abs(volume_data(c,na,nd)["volume_m3"]-.5)<=report["volume_tolerance_m3"]
        np.testing.assert_allclose(ext.free_residual(q),0,atol=1e-13)
        np.testing.assert_array_equal(na[sorted(c.shared),4:7],nd[sorted(c.shared)])
    # A pure volume-normal direction cannot produce an independent tangent.
    g=ext.E.T@volume_data(c,a,d)["gradient"]
    with pytest.raises(ValueError,match="empty independent"):
        finite_volume_pair(c,a,d,ext,g,.01)


def test_volume_gradient_matches_central_difference():
    c,a,d=prism();ext=laplace_extension(c)
    z=np.sin(np.arange(len(ext.wall))+.2);q=ext.extend(z)
    eps=1e-6
    plus=with_geometry(c,a,d,eps*q);minus=with_geometry(c,a,d,-eps*q)
    diff=(volume_data(c,*plus)["volume_m3"]-volume_data(c,*minus)["volume_m3"])/(2*eps)
    assert diff==pytest.approx(volume_data(c,a,d)["gradient"]@q,rel=1e-8,abs=1e-10)


def test_metric_projection_minimum_and_incompatible_constraints():
    M=np.diag([1.,4.]);A=np.array([[1.,1.],[2.,2.]])
    x,rep=minimum_metric_correction(A,[1.,2.],M)
    np.testing.assert_allclose(x,[.8,.2],atol=1e-13)
    assert rep["rank"]==1
    assert rep["kinetic_correction_j"]==pytest.approx(.4)
    with pytest.raises(ValueError,match="incompatible velocity"):
        minimum_metric_correction(A,[1.,3.],M)
    with pytest.raises(ValueError,match="nonpositive kinetic"):
        minimum_metric_correction(A,[1.,2.],np.diag([1.,0.]))
    with pytest.raises(ValueError,match="zero constraint"):
        minimum_metric_correction(np.zeros((1,2)),[1.],M)


def test_velocity_recovery_preserves_old_divergence_and_pressure():
    c,a,d=prism()
    F,S=sorted(c.fluid_ids),sorted(c.solid_ids)
    p=c.points
    a[F,1]=p[F,1];a[F,2]=-p[F,2]
    a[S,8]=p[S,1];a[S,9]=-p[S,2]
    a[F,3]=.5
    # Nonuniform transverse stretch of geometry, cap normals stay fixed.
    ext=laplace_extension(c)
    z=np.cos(np.arange(len(ext.wall))*.37+.4)
    _,arms=finite_volume_pair(c,a,d,ext,z,.01)
    for na,nd,q in arms.values():
        r,report=recover_velocity(c,a,d,na,nd,1060.,1100.)
        assert report["cell_divergence_defect_after_s_inv"]<1e-10
        assert report["normal_cap_velocity_defect_m_s"]<1e-12
        assert report["pressure_unchanged"]
        assert set(report["cap_flux_audit"]["ports"])=={"1","2"}
        np.testing.assert_array_equal(r[:,3:7],na[:,3:7])
        np.testing.assert_array_equal(r[sorted(c.shared),:3],r[sorted(c.shared),7:10])
        M=velocity_mass(c,na,nd,1060.,1100.)
        np.testing.assert_allclose(M,M.T,atol=1e-13)
        assert np.linalg.eigvalsh(M).min()>0


def test_cap_flux_audit_detects_area_change_at_unchanged_normal_velocity():
    c,a,d=prism()
    # Only the independent fluid cap nodes carry axial velocity.
    a[0,0]=2.;a[3,0]=3.
    # Uniform transverse stretch: both triangular cap areas grow by 20%.
    q=np.array([.2*c.points[node,1] if component==1 else 0.
                for _,node,component in c.geometry_keys])
    na,nd=with_geometry(c,a,d,q)
    np.testing.assert_array_equal(a[:,:3],na[:,:3])
    report=cap_flux_audit(c,a,d,na,nd)
    inlet,outlet=report["ports"]["1"],report["ports"]["2"]
    for p in (inlet,outlet):
        assert p["reference_area_m2"]==pytest.approx(.5)
        assert p["current_area_m2"]==pytest.approx(.6)
        assert p["velocity_flux_change_m3_s"]==pytest.approx(0.)
    assert inlet["accepted_outward_flux_m3_s"]==pytest.approx(-1/3)
    assert inlet["repaired_outward_flux_m3_s"]==pytest.approx(-.4)
    assert outlet["accepted_outward_flux_m3_s"]==pytest.approx(.5)
    assert outlet["repaired_outward_flux_m3_s"]==pytest.approx(.6)
    assert report["net_outward_flux_change_m3_s"]==pytest.approx(1/30)
    # The owning cell, not arbitrary face winding, determines the sign.
    c.cap[1]=c.cap[1][:,::-1]
    assert cap_flux_audit(c,a,d,na,nd)==report


def test_cap_flux_audit_zero_geometry_change_and_velocity_delta():
    c,a,d=prism()
    na=a.copy()
    na[0,0]=3.
    report=cap_flux_audit(c,a,d,na,d)
    p=report["ports"]["1"]
    assert p["geometry_flux_change_m3_s"]==pytest.approx(0.)
    assert p["velocity_flux_change_m3_s"]==pytest.approx(-.5)
    assert report["net_outward_flux_change_m3_s"]==pytest.approx(-.5)
