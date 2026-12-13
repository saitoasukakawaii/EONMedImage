"""Analytic checks independent of native FSI execution."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from active_reference_modal import (axis_rotation, constrained_modes, diagnose,
                                    face_operators, solid_matrices, support_balance,
                                    tet4_matrices)


def skew_tet():
    # Nonorthogonal tetrahedron detects a transposed shape gradient.
    return np.array([[.1,.2,.3],[1.1,.4,.6],[.4,1.2,.1],[.2,.6,1.4]])


def test_tet_affine_strain_and_six_rigid_modes():
    x = skew_tet()
    E, nu, rho = 13., .27, 3.
    K, M = tet4_matrices(x,E,nu,rho)
    V = abs(np.linalg.det(x[1:]-x[0]))/6
    A = np.array([[.2,-.4,.1],[.3,-.2,.5],[.6,.1,.4]])
    u = (x@A.T).ravel()
    eps = (A+A.T)/2
    mu, lam = E/(2*(1+nu)), E*nu/((1+nu)*(1-2*nu))
    np.testing.assert_allclose(.5*u@K@u,
        V*(mu*np.sum(eps**2)+.5*lam*np.trace(eps)**2),rtol=1e-12)
    for a in np.eye(3):
        np.testing.assert_allclose(K@np.tile(a,4),0,atol=1e-12)
        np.testing.assert_allclose(K@np.cross(a,x).ravel(),0,atol=1e-12)
        np.testing.assert_allclose(np.tile(a,4)@M@np.tile(a,4),rho*V,rtol=1e-12)
    w=eigh(K,M,eigvals_only=True)
    assert np.count_nonzero(abs(w)<1e-10)==6
    assert w[6]>0
    order=[2,0,1,3]
    ids=(3*np.array(order)[:,None]+np.arange(3)).ravel()
    k,m=tet4_matrices(x[order],E,nu,rho)
    np.testing.assert_allclose(k,K[np.ix_(ids,ids)],atol=1e-12)
    np.testing.assert_allclose(m,M[np.ix_(ids,ids)],atol=1e-12)


def test_face_projection_and_virtual_work():
    points=np.array([[0.,2.,0.],[3.,2.,0.],[0.,0.,2.]])
    faces=np.array([[0,1,2]])
    N,T=face_operators(points,faces,0,[0,0,0])
    q=axis_rotation(points,0,[0,0,0])
    area=np.linalg.norm(np.cross(points[1]-points[0],points[2]-points[0]))/2
    # Unit angle displacement produces constant circumferential projection r=2.
    np.testing.assert_allclose(q.ravel()@T@q.ravel(),4*area)
    # Facet normal is not the nodal radial direction: even the normal-only
    # flat-facet model can resist an infinitesimal axial rotation.
    assert q.ravel()@N@q.ravel()>0
    radial=points.copy();radial[:,0]=0
    np.testing.assert_allclose(T@radial.ravel(),0,atol=1e-14)
    np.testing.assert_allclose(T@np.tile([1,0,0],3),0,atol=1e-14)
    v=.3*q;d=.2*q;k=7.;c=11.
    out=support_balance(points,T,d,v,k,c,0,[0,0,0])
    np.testing.assert_allclose(out["moment_nm"][0],out["axial_virtual_work_nm"])
    np.testing.assert_allclose(out["moment_nm"][0],-(k*.2+c*.3)*4*area)
    np.testing.assert_allclose(out["spring_energy_j"],.5*k*.2**2*4*area)
    np.testing.assert_allclose(out["dissipation_w"],c*.3**2*4*area)
    np.testing.assert_allclose(out["power_on_wall_w"],
                               -k*d.ravel()@T@v.ravel()-out["dissipation_w"])


def test_supported_solid_and_projected_sensitivity():
    points=np.array([[0.,1.,0.],[0.,0.,1.],[0.,-1.,0.],[1.,1.,0.]])
    cells=np.array([[0,1,2,3]])
    faces=np.array([[0,1,3],[1,2,3]])
    q=axis_rotation(points,0,[0,0,0]).ravel()
    K,M=solid_matrices(points,cells,10.,.25,2.)
    baseline=constrained_modes(K,M,np.array([],int),q)
    assert baseline["numerical_zero_modes"]==6
    assert baseline["axial_zero_space_mass_fraction"]==pytest.approx(1.)
    # End normal constraints allow the prescribed axial rotation.
    report=diagnose(points,cells,faces,np.array([0,3,6,9]),
                    young=10.,poisson=.25,density=2.,axis=0,center=[0,0,0],
                    normal_stiffness=.1,normal_damping=.2,
                    theta_stiffness=3.,theta_damping=.5)
    assert report["bulk_only"]["numerical_zero_modes"]==3
    assert report["normal_plus_theta"]["axial_rayleigh_s2"]>report["normal_only"]["axial_rayleigh_s2"]
    rows=report["projected_support_sensitivity"]
    assert all(a["projected_stiffness_nm"]<b["projected_stiffness_nm"]
               for a,b in zip(rows,rows[1:]))
    assert all(a["projected_damping_nm_s"]<b["projected_damping_nm_s"]
               for a,b in zip(rows,rows[1:]))


def test_invalid_geometry_and_axis_rejected():
    x=skew_tet()
    with pytest.raises(ValueError,match="degenerate"):
        tet4_matrices(np.zeros((4,3)),10.,.25,2.)
    with pytest.raises(ValueError,match="connectivity"):
        solid_matrices(x,np.array([[0,1,1,3]]),10.,.25,2.)
    with pytest.raises(ValueError,match="axis"):
        face_operators(np.array([[0.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),
                       np.array([[0,1,2]]),0,[0,0,0])
    K,M=tet4_matrices(x,10.,.25,2.)
    with pytest.raises(ValueError,match="violates"):
        constrained_modes(K,M,np.array([1]),axis_rotation(x,0,[0,0,0]).ravel())
