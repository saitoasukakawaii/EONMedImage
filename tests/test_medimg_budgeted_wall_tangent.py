"""Manufactured budgeted tangent checks; finite acceptance remains separate."""
import numpy as np
import pytest

from eonmedimage.exchange.budgeted_wall_tangent import select_budgeted_tangent


def select(B,J,V,seed,limit=2.,**kwargs):
    return select_budgeted_tangent(B,J,V,seed,length_scale_m=1.,
                                   velocity_scale_m_s=1.,
                                   velocity_rate_budget_s_inv=limit,**kwargs)


def test_high_velocity_mode_is_removed_and_seed_preserved():
    B=np.eye(2)
    J=np.array([[100.,0.,0.],[0.,1.,0.]])
    report,pair=select(B,J,[0.,0.,1.],[1.,1.,0.])
    assert report["state"]=="BUDGETED_LINEAR_TANGENT_COMPUTED"
    assert report["conservative_wall_nullity"]==2
    assert report["low_speed_dimension"]==1
    wall,dv=pair
    np.testing.assert_allclose(wall,[0.,1.,0.],atol=1e-14)
    np.testing.assert_allclose(dv,[0.,-1.],atol=1e-14)
    np.testing.assert_allclose(B@dv+J@wall,0.,atol=1e-14)
    assert report["retained_seed_fraction"]==pytest.approx(2**-.5)
    assert report["velocity_rate_s_inv"]<=2.
    assert report["finite_candidate_qualified"] is False


def test_wide_response_keeps_null_modes_and_shape_screen():
    B=np.array([[1.]])
    J=np.array([[4.,0.,0.]])
    report,pair=select(B,J,[0.,0.,0.],[1.,2.,9.],shape_map=[[0.,1.,0.]])
    assert report["low_speed_dimension"]==2
    assert report["shape_screened_dimension"]==1
    wall,dv=pair
    np.testing.assert_allclose(wall,[0.,1.,0.],atol=1e-14)
    np.testing.assert_allclose(dv,[0.],atol=1e-14)
    assert report["centered_fluid_shape_norm"]==pytest.approx(1.)


def test_solid_only_null_modes_do_not_supply_shape():
    report,pair=select([[1.]],[[4.,0.]],[0.,0.],[1.,1.],
                       shape_map=[[1.,0.]])
    assert report["shape_screened_dimension"]==0
    assert pair is None
    assert report["state"]=="NO_SEED_ALIGNED_LOW_SPEED_DIRECTION"


def test_volume_and_velocity_range_obstruction_enforced():
    B=np.array([[1.],[1.]])
    J=np.array([[1.,0.,0.],[0.,1.,0.]])
    V=np.array([0.,0.,1.])
    report,pair=select(B,J,V,[1.,2.,3.])
    wall,dv=pair
    np.testing.assert_allclose(wall,[2**-.5,2**-.5,0.],atol=1e-12)
    np.testing.assert_allclose(B@dv+J@wall,0.,atol=1e-12)
    assert abs(V@wall)<1e-12
    assert report["velocity_rate_s_inv"]<2.


def test_ambiguous_velocity_rank_does_not_create_direction():
    report,pair=select([[1.,0.],[1.,2e-11]],np.zeros((2,2)),
                       [0.,0.],[1.,1.])
    assert pair is None
    assert report["state"]=="AMBIGUOUS_VELOCITY_RANK"
    assert report["velocity_rank_interval"]["rank_lower"]==1
    assert report["velocity_rank_interval"]["rank_upper"]==2


def test_uncertain_wall_rank_is_excluded_conservatively():
    B=np.ones((4,1))
    J=np.array([[1.,0.,0.],[-1.,0.,0.],[0.,1e-10,0.],[0.,-1e-10,0.]])
    report,pair=select(B,J,[0.,0.,0.],[1.,1.,1.])
    assert report["wall_rank_interval"]["rank_lower"]==1
    assert report["wall_rank_interval"]["rank_upper"]==2
    np.testing.assert_allclose(pair[0],[0.,0.,1.],atol=1e-12)


@pytest.mark.parametrize("J,V,seed,state",[
    ([[100.,0.]], [0.,1.], [1.,0.],"NO_LOW_SPEED_SUBSPACE"),
    ([[100.,0.]], [0.,0.], [1.,0.],"NO_SEED_ALIGNED_LOW_SPEED_DIRECTION"),
    ([[1.,0.]], [0.,1.], [1.,1.],"NO_CONSERVATIVE_WALL_SUBSPACE"),
])
def test_explicit_negative_outcomes(J,V,seed,state):
    B=[[0.]] if state=="NO_CONSERVATIVE_WALL_SUBSPACE" else [[1.]]
    report,pair=select(B,J,V,seed)
    assert pair is None
    assert report["state"]==state
    assert report["finite_candidate_qualified"] is False


def test_physical_scaling_and_invalid_budget():
    report,pair=select_budgeted_tangent([[1.]],[[2.]],[0.],[1.],
                                        length_scale_m=.1,velocity_scale_m_s=10.,
                                        velocity_rate_budget_s_inv=3.)
    np.testing.assert_allclose(pair[1],[-2.],atol=1e-13)
    with pytest.raises(ValueError,match="bounded tangent operands"):
        select([[1.]],[[1.]],[0.],[1.],limit=0.)
