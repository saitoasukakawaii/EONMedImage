"""Manufactured P1 stress and geometry tests, independent of native assembly."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from active_interface_observer import (boundary_owners, face_load, matching_trace,
                                       phase_report, volume_ratios)


def tet():
    return np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])


def test_pressure_sign_and_consistent_linear_face_moment():
    x=tet()
    # z=0 is an outward -z fluid face. Fluid-on-solid pressure is
    # toward -z. Pressure p=1+x+2y, hence int(p)=1.
    p=1+x[:,0]+2*x[:,1]
    out=face_load(x,np.zeros_like(x),p,[0,1,2],1.,np.zeros(3))
    np.testing.assert_allclose(out["force_n"],[0.,0.,-1.],atol=1e-14)
    # int(y*p)=3/8 and int(x*p)=1/3 for the unit right triangle.
    np.testing.assert_allclose(out["moment_nm"],[-3/8,1/3,0.],atol=1e-14)
    assert out["area_m2"]==pytest.approx(.5)
    assert out["trace_power_w"]==0.
    reverse=face_load(x,np.zeros_like(x),p,[2,1,0],1.,np.zeros(3))
    for k in out:
        np.testing.assert_allclose(reverse[k],out[k],atol=1e-14)


def test_linear_shear_reaction_and_trace_power():
    x=tet()
    # u_x=3z+2; tangential shear mu*du_x/dz=12 Pa.
    u=np.zeros_like(x);u[:,0]=3*x[:,2]+2
    out=face_load(x,u,np.zeros(4),[0,1,2],4.,np.zeros(3))
    np.testing.assert_allclose(out["force_n"],[6.,0.,0.],atol=1e-14)
    np.testing.assert_allclose(out["moment_nm"],[0.,0.,-2.],atol=1e-14)
    assert out["trace_power_w"]==pytest.approx(12.)


def test_arbitrary_shape_velocity_pressure_direction_central_difference():
    rng=np.random.default_rng(429)
    x=tet()@np.array([[1.,.2,.1],[.1,1.,.3],[.2,-.1,1.5]])+np.array([.1,.2,.3])
    u=rng.normal(size=(4,3));p=rng.normal(size=4)
    dx=rng.normal(size=(4,3));du=rng.normal(size=(4,3));dp=rng.normal(size=4)
    f=[0,2,3];center=np.array([.2,-.5,.3]);mu=.4
    _,action=face_load(x,u,p,f,mu,center,(dx,du,dp))
    h=1e-6
    plus=face_load(x+h*dx,u+h*du,p+h*dp,f,mu,center)
    minus=face_load(x-h*dx,u-h*du,p-h*dp,f,mu,center)
    for key in action:
        np.testing.assert_allclose(action[key],(plus[key]-minus[key])/(2*h),
                                   rtol=2e-8,atol=2e-9)


def test_objective_rotation_covariance_with_nonzero_load():
    x=tet()+np.array([.3,.2,.6])
    u=np.array([[.2,.1,.4],[.5,.6,.2],[.1,.4,.3],[.8,.1,-.2]])
    p=np.array([.4,.2,.7,1.])
    e=np.array([1.,0.,0.]);center=np.array([.5,.1,.3])
    out,act=face_load(x,u,p,[0,1,2],.2,center,
                      (np.cross(e,x-center),np.cross(e,u),np.zeros(4)))
    np.testing.assert_allclose(act["force_n"],np.cross(e,out["force_n"]),atol=1e-14)
    np.testing.assert_allclose(act["moment_nm"],np.cross(e,out["moment_nm"]),atol=1e-14)
    assert abs(act["trace_power_w"])<1e-14
    assert abs(act["area_m2"])<1e-14


def test_boundary_ownership_and_positive_deformation():
    x=tet();t=np.array([[0,1,2,3]])
    assert boundary_owners(t,np.array([[2,0,1]]),4)==[(0,[2,0,1])]
    np.testing.assert_allclose(volume_ratios(x,2*x,t),8.)
    np.testing.assert_allclose(volume_ratios(x,x+1,t),1.)
    inverted=x.copy();inverted[3,2]=-1.
    with pytest.raises(ValueError,match="inverted"):
        volume_ratios(x,inverted,t)
    with pytest.raises(ValueError,match="exactly one"):
        boundary_owners(np.array([[0,1,2,3],[0,1,2,4]]),np.array([[0,1,2]]),5)


def test_matching_trace_keeps_rotation_and_velocity_mismatch():
    p=tet();angle=np.array([.003,0.,0.])
    d=np.cross(angle,p);v=2*d
    r=matching_trace(p,d,d,v,v)
    assert r["max_displacement_jump_m"]==0.
    assert r["max_velocity_jump_m_s"]==0.
    np.testing.assert_allclose(r["solid_rotation_rad"],angle,atol=1e-14)
    r=matching_trace(p,d,2*d,v,3*v)
    assert r["max_displacement_jump_m"]==pytest.approx(.003)
    assert r["max_velocity_jump_m_s"]==pytest.approx(.012)
    np.testing.assert_allclose(r["rotation_jump_rad"],-angle,atol=1e-14)


def test_full_phase_observes_trace_and_signed_load():
    # An isolated manufactured tet with all four nodes shared is used
    # solely to exercise the aggregation path, not a physical FSI mesh.
    x=tet();cells=np.array([[0,1,2,3]])
    faces=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
    owners=boundary_owners(cells,faces,4)
    zero=np.zeros_like(x);ids=np.arange(4)
    result=phase_report(x,x,cells,cells,faces,owners,ids,ids,zero,zero,
                        zero,np.ones(4),zero,1.,np.zeros(3),0)
    np.testing.assert_allclose(result["fluid_on_solid_force_n"],0.,atol=1e-14)
    np.testing.assert_allclose(result["fluid_on_solid_moment_nm"],0.,atol=1e-14)
    assert result["min_fluid_j"]==pytest.approx(1.)
    assert result["min_solid_j"]==pytest.approx(1.)
    assert result["max_displacement_jump_m"]==0.
