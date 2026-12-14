"""Manufactured joint tangent and physical derivative regressions."""
import numpy as np
import pytest

from eonmedimage.exchange.ale_kinematic_projection import (
    accepted_coordinates, laplace_extension, volume_data, with_geometry,
    velocity_constraints)
from eonmedimage.exchange.cap_flux_projection import cap_flux_rows
from eonmedimage.exchange.joint_kinematic_tangent import (
    chart_tangent, geometry_jacobian, select_tangent)
from test_medimg_cap_flux_projection import prism


def test_geometry_derivative_matches_independent_centered_difference():
    c,a,d=prism()
    # Include nonuniform axial and transverse velocities on the fluid and
    # matching solid aliases; this exercises both divergence and cap rows.
    F,S=sorted(c.fluid_ids),sorted(c.solid_ids)
    a[F,1]=c.points[F,1]+.3*c.points[F,2]
    a[S,8]=c.points[S,1]+.3*c.points[S,2]
    ext=laplace_extension(c)
    B,J,V=geometry_jacobian(c,a,d,ext)
    z=np.cos(np.arange(len(ext.wall))*.37+.4)
    v,_=accepted_coordinates(c,a,d)
    eps=1e-6
    vals=[]
    for sign in (1.,-1.):
        na,nd=with_geometry(c,a,d,sign*eps*ext.extend(z))
        A,_=velocity_constraints(c,na,nd)
        _,Q=cap_flux_rows(c,na,nd)
        vals.append((np.vstack((A,Q))@v,volume_data(c,na,nd)["volume_m3"]))
    np.testing.assert_allclose(J@z,(vals[0][0]-vals[1][0])/(2*eps),rtol=2e-8,atol=2e-9)
    assert V@z==pytest.approx((vals[0][1]-vals[1][1])/(2*eps),rel=2e-8,abs=2e-9)
    assert B.shape==(len(c.fluid)+2,len(v))


def test_left_range_obstruction_and_volume_are_both_enforced():
    # First two constraints have identical velocity rows. Geometry must
    # satisfy their difference; its third coordinate changes volume.
    B=np.array([[1.],[1.]])
    J=np.array([[1.,0.,0.],[0.,1.,0.]])
    V=np.array([0.,0.,1.])
    report,pair=select_tangent(B,J,V,[2.,0.,4.],
                               length_scale_m=.2,velocity_scale_m_s=3.)
    assert report["wall_nullity"]==1
    assert report["state"]=="LINEAR_TANGENT_COMPUTED"
    z,dv=pair
    np.testing.assert_allclose(z,[2**-.5,2**-.5,0.],atol=1e-12)
    np.testing.assert_allclose(B@dv+J@z,0.,atol=1e-12)
    assert abs(V@z)<1e-12
    assert not report["finite_candidate_qualified"]


def test_exclusion_and_empty_tangent_are_explicit():
    B=np.zeros((1,2));J=np.array([[1.,0.]])
    report,pair=select_tangent(B,J,[0.,1.],[1.,1.],
                               length_scale_m=1.,velocity_scale_m_s=1.)
    assert report["wall_nullity"]==0 and pair is None
    assert report["state"]=="NO_USABLE_WALL_TANGENT"
    report,pair=select_tangent(B,np.zeros((1,2)),[0.,0.],[1.,1.],
                               length_scale_m=1.,velocity_scale_m_s=1.,
                               exclude=[[1.,0.]])
    assert report["wall_nullity"]==1
    np.testing.assert_allclose(pair[0],[0.,1.],atol=1e-14)


def test_joint_chart_direction_preserves_first_order_constraints():
    c,a,d=prism()
    ext=laplace_extension(c)
    z=np.sin(np.arange(len(ext.wall))+.2)
    report,pair=chart_tangent(c,a,d,ext,z)
    assert report["state"]=="LINEAR_TANGENT_COMPUTED"
    B,J,V=geometry_jacobian(c,a,d,ext)
    wall,dv=pair
    np.testing.assert_allclose(B@dv+J@wall,0.,atol=1e-9)
    assert abs(V@wall)<1e-10
    assert np.linalg.norm(wall)==pytest.approx(1.)
    for comp in (1,2):
        translation=np.array([float(c.geometry_keys[i][2]==comp) for i in ext.wall])
        assert abs(translation@wall)<1e-10
    assert report["finite_candidate_qualified"] is False


def test_uncertain_wall_modes_are_excluded_without_asserting_rank():
    # Equal velocity rows make the first difference a wall constraint.
    # A second independent wall constraint lies inside the ambiguity band.
    B=np.array([[1.],[1.],[1.],[1.]])
    J=np.array([[1.,0.,0.],[-1.,0.,0.],
                [0.,1e-10,0.],[0.,-1e-10,0.]])
    report,pair=select_tangent(B,J,[0.,0.,0.],[1.,1.,1.],
                               length_scale_m=1.,velocity_scale_m_s=1.)
    assert report["state"]=="CONSERVATIVE_LINEAR_TANGENT_COMPUTED"
    assert report["wall_constraint_rank"] is None
    assert report["wall_nullity"] is None
    assert report["wall_rank_resolved"] is False
    assert report["wall_rank_interval"]["rank_lower"]==1
    assert report["wall_rank_interval"]["rank_upper"]==2
    assert report["conservative_wall_nullity"]==1
    assert report["ambiguous_wall_modes_excluded"] is True
    wall,dv=pair
    np.testing.assert_allclose(wall,[0.,0.,1.],atol=1e-12)
    np.testing.assert_allclose(B@dv+J@wall,0.,atol=1e-12)
    assert report["finite_candidate_qualified"] is False


def test_ambiguous_velocity_range_is_not_eliminated():
    B=np.array([[1.,0.],[1.,2e-11]])
    J=np.zeros((2,2))
    report,pair=select_tangent(B,J,[0.,0.],[1.,1.],
                               length_scale_m=1.,velocity_scale_m_s=1.)
    assert pair is None
    assert report["state"]=="AMBIGUOUS_VELOCITY_RANK"
    assert report["velocity_rank"] is None
    assert report["velocity_rank_interval"]["rank_lower"]==1
    assert report["velocity_rank_interval"]["rank_upper"]==2
    assert report["finite_candidate_qualified"] is False


def test_conservative_screen_can_remove_all_wall_directions():
    B=np.array([[1.],[1.],[1.],[1.]])
    J=np.array([[1.,0.],[-1.,0.],[0.,1e-10],[0.,-1e-10]])
    report,pair=select_tangent(B,J,[0.,0.],[1.,1.],
                               length_scale_m=1.,velocity_scale_m_s=1.)
    assert pair is None
    assert report["state"]=="NO_USABLE_WALL_TANGENT"
    assert report["wall_constraint_rank"] is None
    assert report["conservative_wall_nullity"]==0
