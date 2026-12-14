"""Manufactured transverse impulses and restricted observable-map tests."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from active_transverse_mode_audit import (
    MODES,ARMS,AMP,VELOCITY_SCALE,transverse_velocity,
    expected_transverse,paired_columns)
from active_perturbation_probe_audit import verify_impulse


def test_affine_incompressibility_and_cap_velocity():
    x=np.array([[0.,0.,0.],[1.,.1,.2],[.2,1.,.3],[.1,.2,1.]])
    for coefficients in MODES.values():
        v=transverse_velocity(x,coefficients)
        gradient=np.linalg.solve(x[1:]-x[0],v[1:]-v[0]).T
        assert np.trace(gradient)==pytest.approx(0.,abs=1e-14)
        np.testing.assert_array_equal(v[:,0],0.)
    v=transverse_velocity(x,[1.,1.,1.])
    np.testing.assert_allclose(v,sum(transverse_velocity(x,MODES[k]) for k in ("rotation","stretch","shear")))


def state():
    p=np.array([[0.,1.,2.],[1.,2.,3.],[1.,3.,4.]])
    a=np.zeros((3,10));d=np.zeros((3,3))
    a[1,4:7]=d[1]=[0.,.1,.2]
    a[0,5]=.25;d[2,2]=.5
    mapping={(n,c):-1 for n in (1,2,3) for c in range(10)}
    mapping.update({(1,1):0,(1,2):1,(2,1):2,(2,2):3,
                    (2,8):2,(2,9):3,(3,8):4,(3,9):5})
    q=np.zeros(7);q[6]=.5
    return {"physical":a,"solid_displacement":d,"reduced":q,
            "metadata":np.arange(9),"clock":np.array([.1,.01]),"rigid":np.zeros(2)},p,mapping


def test_stretch_and_shear_current_coordinates_and_alias():
    s,p,m=state()
    for k in ("stretch","shear","mixed"):
        c=AMP*np.array(MODES[k])
        out=expected_transverse(s,p,[1,2,3],{1,2},{2,3},m,c)
        np.testing.assert_array_equal(out["physical"][1,:3],out["physical"][1,7:10])
        np.testing.assert_allclose(out["physical"][0,:3],transverse_velocity([[0.,1.25,2.]],c)[0])
        np.testing.assert_allclose(out["physical"][2,7:],transverse_velocity([[1.,3.,4.5]],c)[0])
        np.testing.assert_array_equal(out["physical"][:,3:7],s["physical"][:,3:7])
        np.testing.assert_array_equal(out["solid_displacement"],s["solid_displacement"])
        assert out["reduced"][6]==s["reduced"][6]
        verify_impulse(s,out,out)
    m[1,1]=-1
    with pytest.raises(ValueError,match="prescribed"):
        expected_transverse(s,p,[1,2,3],{1,2},{2,3},m,[0.,.002,0.])


def manufactured():
    amps=dict(zip(ARMS,(AMP,-AMP,AMP/2,-AMP/2)))
    # Use the same metric for the synthetic output as the real observer.
    # Four output channels with uniform pressure floor 0.01 Pa.
    names=[f"junction.p.{i}" for i in range(4)]
    base=np.array([.5,.4,.3,.2])
    A=np.array([[.2,1.,-.3],[.1,-2.,.5],[1.,.5,0.],[0.,1.,2.]])
    inp={};out={}
    for k,c in MODES.items():
        v=np.array(c)
        inp[k]={arm:amp*VELOCITY_SCALE*v for arm,amp in amps.items()}
        out[k]={arm:base+amp*.01*(A@v) for arm,amp in amps.items()}
    return inp,out,base,names,A


def test_held_out_combined_direction_and_restricted_singular_values():
    inp,out,b,names,A=manufactured()
    report=paired_columns(inp,out,b,names)
    assert report["independent_input_dimension"]==3
    for x in report["linearity"].values():
        assert x["input_mixed_superposition"]["relative"]<1e-12
        assert x["output_mixed_superposition"]["relative"]<1e-10
        np.testing.assert_allclose(x["restricted_observable_singular_values"],np.linalg.svd(A,compute_uv=False),rtol=1e-9)
    assert not report["floquet_qualified"]


def test_wrong_mixed_response_and_missing_direction_are_visible():
    inp,out,b,names,_=manufactured()
    out["mixed"]["plus"]+=np.array([.01,0.,0.,0.])
    r=paired_columns(inp,out,b,names)
    assert r["linearity"]["full"]["output_mixed_superposition"]["relative"]>.5
    inp["shear"]={k:v.copy() for k,v in inp["stretch"].items()}
    with pytest.raises(ValueError,match="dependent"):
        paired_columns(inp,out,b,names)
    out.pop("mixed")
    with pytest.raises(ValueError,match="complete four-mode"):
        paired_columns(inp,out,b,names)
