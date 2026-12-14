"""Independent manufactured impulse and central response regressions."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from active_perturbation_probe_audit import expected_impulse,verify_impulse,directional_response


def state():
    # 1 fluid-only, 2 matching interface, 3 solid-only.
    points=np.array([[0.,1.,2.],[1.,2.,3.],[1.,3.,4.]])
    physical=np.zeros((3,10));d=np.zeros((3,3))
    physical[1,4:7]=d[1]=[0.,.1,.2]
    physical[0,5]=.25;d[2,2]=.5
    # x constraints at the ends; shared tangential velocity columns alias.
    mapping={(n,c):-1 for n in (1,2,3) for c in range(10)}
    mapping.update({(1,1):0,(1,2):1,(2,1):2,(2,2):3,
                    (2,8):2,(2,9):3,(3,8):4,(3,9):5})
    q=np.zeros(7);q[6]=.5
    return {"physical":physical,"solid_displacement":d,"reduced":q,
            "metadata":np.arange(9),"clock":np.array([.1,.01]),"rigid":np.zeros(2)},points,mapping


def test_current_coordinates_and_matching_aliases_preserve_geometry():
    s,p,m=state()
    expected=expected_impulse(s,p,[1,2,3],{1,2},{2,3},m,.002)
    np.testing.assert_allclose(expected["physical"][0,:3],[0.,-.004,.0025])
    np.testing.assert_allclose(expected["physical"][1,:3],[0.,-.0064,.0042])
    np.testing.assert_array_equal(expected["physical"][1,:3],expected["physical"][1,7:])
    np.testing.assert_allclose(expected["physical"][2,7:],[0.,-.009,.006])
    np.testing.assert_array_equal(expected["solid_displacement"],s["solid_displacement"])
    np.testing.assert_array_equal(expected["physical"][:,3:7],s["physical"][:,3:7])
    assert expected["reduced"][6]==s["reduced"][6]
    verify_impulse(s,expected,expected)
    wrong={k:v.copy() for k,v in expected.items()}
    wrong["physical"][0,4]=1e-9
    with pytest.raises(ValueError,match="impulse"):
        verify_impulse(s,wrong,expected)


def test_nonadmissible_map_and_inconsistent_trace_rejected():
    s,p,m=state()
    m[1,1]=-1
    with pytest.raises(ValueError,match="prescribed"):
        expected_impulse(s,p,[1,2,3],{1,2},{2,3},m,.002)
    s,p,m=state();s["physical"][1,8]=.1
    with pytest.raises(ValueError,match="trace"):
        expected_impulse(s,p,[1,2,3],{1,2},{2,3},m,.002)


def test_two_amplitude_response_and_even_defect():
    w=.004
    def f(x):return np.array([1.+2*x+x*x,3.-4*x+2*x*x])
    vals={k:f(v) for k,v in zip(("base","plus","minus","plus-half","minus-half"),(0.,w,-w,w/2,-w/2))}
    report=directional_response(vals,["junction.p.0","junction.p.1"],w)
    assert report["relative_amplitude_disagreement"]<1e-12
    assert report["full_even_defect_l2"]/report["half_even_defect_l2"]==pytest.approx(4.)
    vals.pop("minus")
    with pytest.raises(ValueError,match="complete paired"):
        directional_response(vals,["junction.p.0","junction.p.1"],w)
