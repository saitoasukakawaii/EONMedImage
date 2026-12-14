"""Independent BE kinematic chart manufactured regressions."""
from pathlib import Path
import sys
import numpy as np
import pytest
from eonmedimage.exchange.state_chart import StateChart,expand,gather_aliases,nullspace,tet_data
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from active_native_discrete_audit import expected_map


def prism():
    points=np.array([[0.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                     [1.,0.,0.],[1.,1.,0.],[1.,0.,1.],
                     [0.,1.,1.],[1.,1.,1.]])
    fluid=np.array([[0,1,2,5],[0,1,4,5],[0,3,4,5]])
    solid=np.array([[1,2,6,7],[1,2,5,7],[1,4,5,7]])
    mf={(n,0) for n in range(6)}
    sf={(n,0) for n in (1,2,4,5,6,7)}
    caps={1:np.array([[0,1,2]]),2:np.array([[3,4,5]])}
    return points,fluid,solid,mf,sf,caps


def test_separate_velocity_and_history_coordinates_and_native_rows():
    p,f,s,mf,sf,caps=prism()
    c=StateChart(*prism())
    assert c.shared=={1,2,4,5}
    assert np.array_equal(c.fu[1],c.sv[1])
    assert np.array_equal(c.md[1],c.sd[1])
    assert c.fu[0,0]>=0 and c.md[0,0]==-1
    keys,_=expected_map(p,f+1,s+1,{(n+1,k) for n,k in mf},{(n+1,k) for n,k in sf})
    independent=sorted({key for key,_ in keys.values() if key is not None})
    lookup={key:i for i,key in enumerate(independent)}
    dt=.125
    mapping={}
    for slot,(key,trace) in keys.items():
        j=lookup.get(key,-1)
        mapping[slot]=(j,-1 if trace else j,0. if j<0 else dt if trace else 1.)
    native=c.native_rows(mapping,dt)
    assert native["native_rows"]==len(independent)
    assert len(native["pressure_rows"])==6
    for j,key in enumerate(c.geometry_keys):
        assert (native["geometry_newton_rows"][j]>=0)==(key[0]=="ale_displacement")
    mapping[2,5]=(mapping[2,5][0],mapping[2,5][0],dt)
    with pytest.raises(ValueError,match="trial/test"):
        c.native_rows(mapping,dt)


def test_current_configuration_gradient_and_affine_velocity_projection():
    c=StateChart(*prism())
    a=np.zeros((len(c.points),10));d=np.zeros((len(c.points),3))
    # A nontrivial common affine deformation preserving the x cap planes.
    for n in c.fluid_ids:a[n,4:7]=[0.,.1*c.points[n,1],-.1*c.points[n,2]]
    for n in c.solid_ids:d[n]=[0.,.1*c.points[n,1],-.1*c.points[n,2]]
    xf,xs,fd,sd,grad=c.coordinates(a,d)
    for coords,ids,g in zip(xf[c.fluid],c.fluid,grad):
        np.testing.assert_allclose(coords.T@g,np.eye(3),atol=1e-14)
    z=c.constraints(a,d)
    v=z["velocity"];g=z["geometry"]
    assert v.basis.shape[1]>=3 and g.basis.shape[1]>0
    for obj in (v,g):
        np.testing.assert_allclose(obj.basis.T@obj.basis,np.eye(obj.basis.shape[1]),atol=1e-12)
        assert np.linalg.norm(obj.matrix@obj.basis)<1e-11
    for field in (lambda x:np.column_stack((0*x[:,0],-x[:,2],x[:,1])),
                  lambda x:np.column_stack((0*x[:,0],x[:,1],-x[:,2])),
                  lambda x:np.column_stack((0*x[:,0],x[:,2],x[:,1]))):
        u=np.zeros((len(a),3));w=np.zeros_like(u)
        F,S=sorted(c.fluid_ids),sorted(c.solid_ids)
        u[F]=field(xf[F]);w[S]=field(xs[S])
        x=gather_aliases(len(c.velocity_keys),((c.fu,u),(c.sv,w)))
        np.testing.assert_allclose(v.project(x),x,atol=1e-12)
        np.testing.assert_allclose(z["cell_divergence"]@x,0.,atol=1e-12)
        np.testing.assert_allclose(z["cap_normal"]@x,0.,atol=1e-12)


def test_geometry_first_variation_and_finite_volume_check():
    c=StateChart(*prism());n=len(c.points)
    a=np.zeros((n,10));d=np.zeros((n,3))
    z=c.constraints(a,d)
    direction=z["geometry"].project(np.arange(len(c.geometry_keys),dtype=float)+1.)
    direction/=np.linalg.norm(direction)
    assert abs(z["volume_gradient_m2"]@direction)<1e-12
    r=c.geometry_probe(a,d,direction,.001)
    assert abs(r["first_volume_variation_m2"])<1e-12
    for x in r["paired"].values():
        assert x["minimum_fluid_j"]>0. and x["minimum_solid_j"]>0.
        assert abs(x["volume_change_m3"])<1e-6
    # Expanding chart coordinates automatically preserves aliases.
    m,s=expand(c.md,direction),expand(c.sd,direction)
    np.testing.assert_array_equal(m[sorted(c.shared)],s[sorted(c.shared)])
    for n,k in c.mesh_fixed:assert m[n,k]==0.


def test_fail_closed_aliases_caps_and_rank():
    c=StateChart(*prism())
    a=np.zeros((len(c.points),10));d=np.zeros((len(a),3))
    a[1,1]=1.
    with pytest.raises(ValueError,match="trace"):
        c.constraints(a,d)
    p,f,s,mf,sf,caps=prism()
    mf.remove((1,0))
    with pytest.raises(ValueError,match="incompatible shared"):
        StateChart(p,f,s,mf,sf,caps)
    with pytest.raises(ValueError,match="inconsistent shared"):
        gather_aliases(1,((np.array([0]),np.array([1.])),(np.array([0]),np.array([2.]))))
    with pytest.raises(ValueError,match="prescribed"):
        gather_aliases(1,((np.array([-1,0]),np.array([1.,2.])),))
    z=nullspace(np.array([[1.,0.],[2.,0.],[0.,0.]]),2)
    assert z.rank==1
    np.testing.assert_allclose(z.project([3.,4.]),[0.,4.])
    with pytest.raises(ValueError,match="ambiguous"):
        nullspace(np.array([[1.,0.],[1.,2e-11]]),2)


def test_tet_data_gradient_nonsymmetric_skew():
    p=np.array([[.1,.2,.3],[1.1,.4,.6],[.4,1.2,.1],[.2,.6,1.4]])
    det,g=tet_data(p,np.array([[0,1,2,3]]))
    np.testing.assert_allclose(p.T@g[0],np.eye(3),atol=1e-14)
    np.testing.assert_allclose(g[0].sum(0),0.,atol=1e-14)


def test_direction_audit_never_certifies_inadmissible_raw_direction():
    z=nullspace(np.array([[1.,0.,0.]]),3)
    raw,projected,report=z.audit_direction([1.,2.,0.])
    assert report["state"]=="RAW_OUTSIDE_STRICT_CHART"
    assert not report["raw_strict_chart_member"]
    assert report["relative_projection_residual"]>1e-10
    assert report["normalized_constraint_residual"]>1e-10
    assert report["projected_normalized_constraint_residual"]<1e-10
    np.testing.assert_allclose(projected,[0.,1.,0.],atol=1e-14)
    assert np.linalg.norm(raw-projected)>0.
    _,_,report=z.audit_direction([0.,1.,1.])
    assert report["raw_strict_chart_member"]
    with pytest.raises(ValueError,match="no usable strict projection"):
        z.audit_direction([1.,0.,0.])
    with pytest.raises(ValueError,match="strict direction tolerance"):
        z.audit_direction([0.,1.,0.],tol=1e-5)
