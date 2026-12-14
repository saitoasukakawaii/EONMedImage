import math
import pytest
from eonmedimage.exchange.frozen_ring_pressure import ElasticPort,FrozenRing,NAMES


def model():
    return ElasticPort(1e-4,8000.,1060.,1000.,8.)


def ring():
    a=model()
    p=(1800.,2200.,1900.)
    rp,rd=1e8,2e8
    caps=(a.inward(p[1]),-2e-6)
    return FrozenRing(a,a,p[0]+rp*a.inward(p[0]),p[2]-rd*caps[1],rp,rd,caps),p


def test_three_known_roots_and_orientation():
    r,p=ring()
    result=r.solve((1850.,2150.,1950.),500.)
    assert result["frozen_3d_flow_closure"]
    assert result["candidate_pressures_pa"]==pytest.approx(p,abs=1e-4)
    for name in NAMES:
        row=result["candidate_junctions"][name]
        assert abs(row["residual_m3_s"])<=row["budget_m3_s"]
    assert not result["native_coupled_restart_qualified"]
    assert not result["history_modified"]


def test_unbracketed_root_does_not_publish_partial_solution():
    r,p=ring()
    result=r.solve((1850.,p[1],p[2]),10.)
    assert not result["frozen_3d_flow_closure"]
    assert result["candidate_pressures_pa"] is None
    assert result["attempts"][NAMES[0]]["state"]=="NO_BRACKETED_ROOT"


def test_exact_source_closure():
    r,p=ring()
    result=r.solve(p,100.)
    assert result["candidate_pressures_pa"]==list(p)
    assert all(x["iterations"]==0 for x in result["attempts"].values())


def test_monotonic_subcritical_elastic_flow():
    m=model()
    lo,hi=m.interior_bounds()
    assert m.inward(lo)<m.inward((lo+hi)/2)<m.inward(hi)
    with pytest.raises(ValueError,match="subcritical"):
        m.inward(hi+100.)


def test_observed_elastic_anchor_and_sign():
    a=model();p=2000.;r=1+(p-a.offset)/a.beta
    A=a.area0*r*r;c=math.sqrt(a.beta*r/(2*a.rho));q=-a.inward(p)
    observation={"area_m2":A,"pressure_pa":p,"outward_flow_m3_s":q,
                 "inward_flow_m3_s":-q,"port_mach":abs(q/A)/c,
                 "wall_parameters":{"face_reference_area_m2":a.area0,"face_beta_pa":a.beta,
                     "density_kg_m3":a.rho,"external_pressure_pa":a.offset,"diastolic_pressure_pa":0.}}
    observed=ElasticPort.from_observation(observation)
    assert observed.inward(p+20.)==pytest.approx(a.inward(p+20.))
    observation["inward_flow_m3_s"]=q
    with pytest.raises(ValueError,match="anchor observation"):
        ElasticPort.from_observation(observation)


@pytest.mark.parametrize("radius",[0.,-1.,float("nan"),float("inf")])
def test_invalid_pressure_radius(radius):
    r,p=ring()
    with pytest.raises(ValueError):
        r.solve(p,radius)
