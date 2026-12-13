"""One-factor semantics, conservative phase comparison and support identities."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from active_matched_study import ARMS,contrast
from active_matched_review import (PRESSURES,FLOWS,phase_data,restrict,compare,apparent_order)
from active_mechanical_observer import p1_moments,be_support_interval


def test_one_factor_semantics():
    f={"phases":128,"period_s":.8,"dt_s":.8/128,"cycles":8,
       "circumferential_support":{"stiffness_pa_m":2000.,"damping_pa_s_m":100.}}
    s={"physics":{"dt":.8/128,"steps":1026,"young":1e5}}
    g={"geometry":{"axial_size":20.,"sectors":8,"wall_layers":1}}
    originals=copy.deepcopy((f,s,g))
    for name,(kind,factor) in ARMS.items():
        a,b,c=contrast(f,s,g,name)
        if kind=="stiffness":
            assert a["circumferential_support"]["stiffness_pa_m"]==2000.*factor
            a["circumferential_support"]["stiffness_pa_m"]=2000.
        if kind=="damping":
            assert a["circumferential_support"]["damping_pa_s_m"]==100.*factor
            a["circumferential_support"]["damping_pa_s_m"]=100.
        if kind=="time":
            assert a["phases"]==128/factor
            assert a["dt_s"]==.8/a["phases"]
            assert b["physics"]["steps"]==8*a["phases"]+2
            a["phases"]=128;a["dt_s"]=.8/128
            b["physics"]["dt"]=.8/128;b["physics"]["steps"]=1026
        if kind=="axial":
            assert c["geometry"]["axial_size"]==20.*factor
            c["geometry"]["axial_size"]=20.
        assert (a,b,c)==originals
    assert (f,s,g)==originals


def data(n,error=0.):
    t=np.arange(1,n+1)/n
    # Exact endpoint pressure, exact interval mean of linear flow.
    return {"pressure":np.tile((t+error)[:,None],(1,3)),
            "flow":np.tile((t-.5/n+error)[:,None],(1,6))}


def test_nested_pressure_and_conservative_flow():
    coarse,fine=data(4),data(16)
    for key in coarse:
        np.testing.assert_allclose(restrict(fine,4)[key],coarse[key],atol=1e-15)
    assert np.allclose(restrict(fine,4)["flow"].mean(0),fine["flow"].mean(0))
    out=compare(coarse,fine)
    assert out["flow"]["channels"][FLOWS[0]]["rms_difference"]==pytest.approx(0.)
    with pytest.raises(ValueError,match="nested"):
        restrict(fine,3)


def test_observed_order_only_for_decreasing_aligned_difference():
    a,b,c=data(4,.04),data(8,.02),data(16,.01)
    out=apparent_order(a,b,c)
    assert out["pressure"][PRESSURES[0]]["apparent_order"]==pytest.approx(1.)
    assert out["flow"][FLOWS[0]]["apparent_order"]==pytest.approx(1.)
    out=apparent_order(a,b,data(16,.03))
    assert out["pressure"][PRESSURES[0]]["apparent_order"] is None
    out=apparent_order(data(4),data(8),data(16))
    assert out["flow"][FLOWS[0]]["apparent_order"] is None


def test_common_beat_not_final_or_interpolated():
    names=list(PRESSURES+FLOWS)
    a=np.arange(4*4*len(names),dtype=float).reshape(-1,len(names))
    t=phase_data(a,names,4,3)
    np.testing.assert_array_equal(t["pressure"],a[8:12,:3])
    with pytest.raises(ValueError,match="complete"):
        phase_data(a[:-1],names,4,3)
    with pytest.raises(ValueError,match="missing"):
        phase_data(a[:,:-1],names[:-1],4,3)


def test_exact_p1_mass_energy_momentum_and_angular_momentum():
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    cells=np.array([[0,1,2,3]])
    v=np.broadcast_to([0.,1.,0.],x.shape)
    solid=p1_moments(x,2*x,v,cells,6.,reference_mass=True,center=[0.,0.,0.])
    fluid=p1_moments(x,2*x,v,cells,6.,reference_mass=False,center=[0.,0.,0.])
    assert solid["mass_kg"]==pytest.approx(1.)
    assert fluid["mass_kg"]==pytest.approx(8.)
    assert solid["kinetic_j"]==pytest.approx(.5)
    np.testing.assert_allclose(solid["linear_momentum_kg_m_s"],[0.,1.,0.])
    np.testing.assert_allclose(solid["angular_momentum_kg_m2_s"],[-.5,0.,.5])
    # Linear rotation about z: analytic integral of x^2+y^2 = 1/30.
    v=np.cross([0.,0.,1.],x)
    result=p1_moments(x,x,v,cells,6.,reference_mass=True,center=[0.,0.,0.])
    assert result["kinetic_j"]==pytest.approx(.1)
    assert result["angular_momentum_kg_m2_s"][2]==pytest.approx(.2)


def test_be_support_identity_does_not_hide_numerical_loss():
    H=np.array([[2.,.25],[.25,1.]])
    d0=np.array([.2,.3]);v=np.array([.4,-.2]);dt=.125
    d1=d0+dt*v
    result=be_support_interval(H,d0,d1,v,7.,3.,dt)
    assert result["be_spring_numerical_loss_j"]>0.
    assert result["physical_damping_loss_j"]>0.
    assert abs(result["support_identity_defect_j"])<1e-14
    result=be_support_interval(H,d0,d1+.1,v,7.,3.,dt)
    assert result["max_be_displacement_defect_m"]==pytest.approx(.1)
    assert abs(result["support_identity_defect_j"])>.01


def test_real_frozen_fixture_preparation_and_tamper(tmp_path):
    pytest.importorskip("eonmesh")
    pytest.importorskip("meshio")
    from active_cycle_multiscale import setup
    from active_matched_study import prepare,check_plan
    from eonmedimage.exchange.bundle import digest
    import json
    base=tmp_path/"base";study=tmp_path/"study"
    setup(base,8,128,True)
    original=digest(base/"fixture.json")
    prepared=prepare(base,study,"a"*64,1)
    assert prepared["state"]=="PREPARED_NOT_SOLVED"
    assert digest(base/"fixture.json")==original
    plan=check_plan(study,prepared["plan_sha256"])
    assert len(plan["arms"])==9
    baseline=study/"inputs/baseline"
    fine=study/"inputs/axial-fine"
    assert digest(baseline/"native/manifest.json")==digest(fine/"native/manifest.json")
    assert digest(baseline/"mesh/manifest.json")!=digest(fine/"mesh/manifest.json")
    # Rehash an altered variant: the independent contrast check still fails.
    f=study/"inputs/damping-half/fixture.json"
    obj=json.loads(f.read_text());obj["pump"]["initial_pressure_pa"]=.7
    f.write_text(json.dumps(obj))
    plan["arms"]["damping-half"]["files"]["fixture.json"]=digest(f)
    (study/"plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError,match="one-factor semantics"):
        check_plan(study)
