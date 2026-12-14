"""Independent physical acceptance and retained negative-arm tests."""
import sys
from pathlib import Path

import numpy as np
import pytest

from eonmedimage.exchange.ale_kinematic_projection import accepted_coordinates, laplace_extension
from eonmedimage.exchange.independent_kinematic_receipt import verify_candidate, _physical_rows
from eonmedimage.exchange.nonlinear_joint_projection import correct_joint_candidate
from test_medimg_cap_flux_projection import prism
from test_medimg_nonlinear_joint_projection import volume_seed

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from active_independent_kinematic_receipt import ARMS, verify_cases


def test_independent_cartesian_cap_and_tet_rows():
    c,a,d=prism()
    v,_=accepted_coordinates(c,a,d)
    _,volume,rows,values=_physical_rows(c,a,d)
    assert volume==pytest.approx(.5)
    np.testing.assert_allclose(values,rows@v,rtol=0,atol=1e-14)
    np.testing.assert_allclose(values[-2:],[-1/3,1/3],rtol=0,atol=1e-14)
    c.cap[1]=c.cap[1][:,::-1]
    _,_,_,reversed_values=_physical_rows(c,a,d)
    np.testing.assert_array_equal(values,reversed_values)


@pytest.mark.parametrize("sign",[-1.,1.])
def test_independent_finite_gates_and_tampered_fields(sign):
    c,a,d=prism()
    a[:,:3]=0.
    a[:,7:10]=0.
    ext=laplace_extension(c)
    seed=volume_seed(c,a,d,ext)
    v,_=accepted_coordinates(c,a,d)
    dv=np.zeros_like(v)
    before=a.copy(),d.copy()
    report,result=correct_joint_candidate(c,a,d,ext,seed,dv,sign*.002,1060.,1100.)
    assert result is not None,report
    b,e,q=result
    audit=verify_candidate(c,a,d,b,e,q,seed,dv,sign*.002)
    assert audit["native_dae_qualified"] is False
    assert abs(audit["volume_defect_m3"])<=audit["volume_budget_m3"]
    assert audit["cap_flux_defects_m3_s"]==[0.,0.]
    changed=b.copy()
    changed[0,3]+=1.
    with pytest.raises(ValueError,match="binding"):
        verify_candidate(c,a,d,changed,e,q,seed,dv,sign*.002)
    changed_q=q.copy()
    changed_q[ext.wall[0]]+=.01
    with pytest.raises(ValueError,match="binding"):
        verify_candidate(c,a,d,b,e,changed_q,seed,dv,sign*.002)
    with pytest.raises(ValueError,match="signed wall"):
        verify_candidate(c,a,d,b,e,q,seed,dv,-sign*.002)
    np.testing.assert_array_equal(a,before[0])
    np.testing.assert_array_equal(d,before[1])


def test_negative_arms_not_physical_success_and_no_hidden_arrays():
    c,a,d=prism()
    report={"finite_compatible_arms":0,"cases":{
        key:{"state":"NO_QUALIFIED_LINEAR_PREDICTOR","reason":"test obstruction",
             "finite_candidate_qualified":False} for key in ARMS}}
    results,n=verify_cases(c,a,d,report,{})
    assert n==0 and all(x["state"]=="RETAINED_NEGATIVE_NOT_REPROVED" for x in results.values())
    with pytest.raises(ValueError,match="extra or rejected"):
        verify_cases(c,a,d,report,{"full_plus_physical":a})
    report["finite_compatible_arms"]=1
    with pytest.raises(ValueError,match="count mismatch"):
        verify_cases(c,a,d,report,{})
