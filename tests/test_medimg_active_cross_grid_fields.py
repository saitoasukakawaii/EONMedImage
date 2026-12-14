"""Manufactured affine fields, nonnested meshes and modal differences."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from active_cross_grid_fields import TetGrid,CrossGrid
from active_cycle_modal_differences import compare_cycles


def meshes():
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    y=np.vstack((x,x.mean(0)))
    coarse=TetGrid(x,np.array([[0,1,2,3]]))
    fine=TetGrid(y,np.array([[4,1,2,3],[0,4,2,3],[0,1,4,3],[0,1,2,4]]))
    return coarse,fine


def test_affine_exact_cross_grid_and_constant_error():
    a,b=meshes()
    for components in (1,3):
        coeff=np.arange(3*components,dtype=float).reshape(3,components)+1.
        va=a.points@coeff+.2
        vb=b.points@coeff+.2
        v=np.stack([va,2*va])
        w=np.stack([vb,2*vb])
        g=CrossGrid(a,b)
        r=g.compare(v,w)
        for name in ("grid_a_quadrature","grid_b_quadrature"):
            assert r[name]["spacetime_rms"]<2e-14
        r=g.compare(v,w+2)
        for name in ("grid_a_quadrature","grid_b_quadrature"):
            assert r[name]["spacetime_rms"]==pytest.approx(2*np.sqrt(components))
            assert r[name]["sampled_max"]==pytest.approx(2*np.sqrt(components))


def test_linear_square_integral_and_zero_norm():
    a,b=meshes()
    r=CrossGrid(a,b).compare(a.points[None,:,0],np.zeros((1,len(b.points))))
    for name in ("grid_a_quadrature","grid_b_quadrature"):
        assert r[name]["spacetime_rms"]==pytest.approx(np.sqrt(.1))
        assert r[name]["relative_l2_symmetric"]==pytest.approx(1.)
    r=CrossGrid(a,b).compare(np.zeros((1,4)),np.zeros((1,5)))
    assert r["grid_a_quadrature"]["relative_l2_symmetric"] is None


def test_internal_kink_reports_quadrature_disagreement():
    a,b=meshes()
    r=CrossGrid(a,b).compare(np.zeros((1,4)),np.array([[0.,0.,0.,0.,1.]]))
    # Exact integral of the square of the interior hat over fine cells.
    assert r["grid_b_quadrature"]["spacetime_rms"]==pytest.approx(np.sqrt(.1))
    assert r["rms_quadrature_disagreement"]>1e-5


def test_coverage_and_bad_cells_fail_closed():
    a,b=meshes()
    with pytest.raises(ValueError,match="coverage"):
        CrossGrid(a,TetGrid(b.points+3,b.cells))
    with pytest.raises(ValueError,match="measures"):
        CrossGrid(a,TetGrid(2*b.points,b.cells))
    with pytest.raises(ValueError,match="degenerate"):
        TetGrid(np.zeros((4,3)),np.array([[0,1,2,3]]))
    with pytest.raises(ValueError,match="matched phase"):
        CrossGrid(a,b).compare(np.zeros((2,4)),np.zeros((1,5)))


def test_successive_beat_ratios_and_sign_without_floquet_inference():
    a,_=meshes()
    q=np.cross([1.,0.,0.],a.points-a.points.mean(0))
    phases=4
    factors=np.repeat([1.,2.,4.,8.],phases)
    waveform=np.tile([1.,2.,-1.,.5],4)
    displacement=(factors*waveform)[:,None,None]*q[None]*1e-5
    velocity=3*displacement
    r=compare_cycles(a.points,displacement,velocity,phases,0,.8)
    assert r["comparisons"][0]["observed_norm_ratio"] is None
    assert r["comparisons"][1]["observed_norm_ratio"]==pytest.approx(2.)
    assert r["comparisons"][2]["observed_signed_projection_ratio"]==pytest.approx(2.)
    assert r["comparisons"][2]["observed_difference_cosine"]==pytest.approx(1.)
    z=compare_cycles(a.points,np.zeros_like(displacement),np.zeros_like(velocity),phases,0,.8)
    assert z["comparisons"][-1]["observed_norm_ratio"] is None
    with pytest.raises(ValueError,match="three complete"):
        compare_cycles(a.points,displacement[:-1],velocity[:-1],phases,0,.8)


def test_pinned_eonmesh_axial_domains_have_bidirectional_coverage():
    tube=pytest.importorskip("eonmesh.tube")
    base={"type":"tube","stations":[{"x":0,"radius":20,"thickness":3},
          {"x":40,"radius":20,"thickness":3}],
          "sectors":8,"radial_layers":3,"wall_layers":1,"growth":2.}
    grids=[]
    for h in (20.,10.,5.):
        points,cells,regions,_=tube.generate({**base,"axial_size":h},.001)
        domains={}
        for tag in (tube.FLUID,tube.SOLID):
            t=cells[regions==tag]
            ids,inv=np.unique(t,return_inverse=True)
            domains[tag]=TetGrid(points[ids],inv.reshape(t.shape))
        grids.append(domains)
    for a,b in zip(grids,grids[1:]):
        for tag in (tube.FLUID,tube.SOLID):
            x,y=a[tag],b[tag]
            r=CrossGrid(x,y).compare(x.points[None,:,:],y.points[None,:,:])
            assert r["grid_a_quadrature"]["spacetime_rms"]<1e-12
            assert r["grid_b_quadrature"]["spacetime_rms"]<1e-12
