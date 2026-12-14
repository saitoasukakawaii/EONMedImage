"""Manufactured nonlinear correction and search/acceptance separation."""
import numpy as np
import pytest

from eonmedimage.exchange.ale_kinematic_projection import (
    accepted_coordinates, cap_flux_audit, laplace_extension, volume_data,
    velocity_constraints)
from eonmedimage.exchange.nonlinear_joint_projection import (
    correct_joint_candidate, damped_step)
from test_medimg_cap_flux_projection import prism


def test_damped_search_step_reduces_redundant_system():
    A=np.array([[1.,2.],[2.,4.],[0.,0.]])
    b=np.array([1.,2.,.5])
    step,info=damped_step(A,b)
    np.testing.assert_allclose((b+A@step)[:2],0.,atol=1e-12)
    assert (b+A@step)[2]==.5  # Unattainable component is not erased.
    assert info["damping"]>0.
    assert np.linalg.norm(step)<1.


def test_damped_step_rejects_nonfinite_or_wrong_shape():
    with pytest.raises(ValueError,match="Newton system"):
        damped_step(np.eye(2),[0.,np.nan])
    with pytest.raises(ValueError,match="Newton system"):
        damped_step(np.eye(2),[0.])


def volume_seed(c,a,d,ext):
    # A transverse seed supported on the shared fluid/solid wall.
    # Remove translation; give it a small volume-normal contamination.
    # The remaining finite shape change must not be erased by correction.
    ids=np.array([j for j,k in enumerate(ext.wall)
                  if c.geometry_keys[k][2]==1 and c.geometry_keys[k][1] in c.shared])
    g=(volume_data(c,a,d)["gradient"]@ext.E)[ids]
    g=g-g.mean()
    assert np.linalg.norm(g)>1e-12
    n=g/np.linalg.norm(g)
    raw=np.arange(len(ids),dtype=float)**2
    raw-=raw.mean()
    tangent=raw-n*(n@raw)
    assert np.linalg.norm(tangent)>1e-12
    z=np.zeros(len(ext.wall))
    z[ids]=tangent/np.linalg.norm(tangent)+.03*n
    return z/np.linalg.norm(z)


@pytest.mark.parametrize("sign",[-1.,1.])
def test_nonlinear_volume_correction_and_original_gates(sign):
    c,a,d=prism()
    a[:,:3]=0.
    a[:,7:10]=0.
    before=a.copy(),d.copy()
    ext=laplace_extension(c)
    seed=volume_seed(c,a,d,ext)
    v,_=accepted_coordinates(c,a,d)
    report,pair=correct_joint_candidate(c,a,d,ext,seed,np.zeros_like(v),
                                         sign*.002,1060.,1100.)
    assert pair is not None,report
    assert report["state"]=="DETACHED_NONLINEAR_KINEMATIC_CANDIDATE"
    assert report["finite_candidate_qualified"] is True
    assert len(report["history"])>=2
    assert report["wall_correction_m"]>0.
    assert report["wall_correction_m"]<=report["wall_correction_budget_m"]
    assert abs(report["volume_defect_m3"])<=report["volume_tolerance_m3"]
    out,nd,q=pair
    v1,_=accepted_coordinates(c,out,nd)
    A0,_=velocity_constraints(c,a,d)
    A1,_=velocity_constraints(c,out,nd)
    np.testing.assert_array_equal(A1@v1,A0@v)
    np.testing.assert_array_equal(out[:,3],a[:,3])
    np.testing.assert_allclose(ext.free_residual(q),0.,atol=1e-12)
    for p in cap_flux_audit(c,a,d,out,nd)["ports"].values():
        assert p["total_flux_change_m3_s"]==0.
    np.testing.assert_array_equal(a,before[0])
    np.testing.assert_array_equal(d,before[1])
    assert report["native_dae_qualified"] is False


def test_predictor_budget_cannot_be_bypassed():
    c,a,d=prism()
    ext=laplace_extension(c)
    seed=volume_seed(c,a,d,ext)
    v,_=accepted_coordinates(c,a,d)
    report,pair=correct_joint_candidate(c,a,d,ext,seed,np.ones_like(v)*1e9,
                                         .001,1060.,1100.)
    assert pair is None
    assert report["finite_candidate_qualified"] is False
    assert "budget" in report["reason"]


def test_excluded_translation_is_not_a_shape_candidate():
    c,a,d=prism()
    ext=laplace_extension(c)
    wall=np.array([float(c.geometry_keys[i][2]==1) for i in ext.wall])
    wall/=np.linalg.norm(wall)
    v,_=accepted_coordinates(c,a,d)
    with pytest.raises(ValueError,match="excluded translation"):
        correct_joint_candidate(c,a,d,ext,wall,np.zeros_like(v),.001,1060.,1100.)
