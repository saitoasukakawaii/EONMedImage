"""Bind verified same-time observations to the frozen-ring pressure solve.

No native observer, time integrator, or checkpoint writer is called here.
"""
import math
import re

import numpy as np

from .frozen_ring_pressure import ElasticPort, FrozenRing, NAMES, FLOW_ATOL, FLOW_RTOL
from .low_dimensional_state import zero_algebraic


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(value, size):
    out = np.asarray(value, float)
    require(out.shape == (size,) and np.isfinite(out).all(), "invalid SI operand vector")
    return out


def sha256(value):
    require(isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value) is not None,
            "invalid SHA-256 operand")
    return value


def close_flow(a,b):
    return abs(a-b) <= FLOW_ATOL+FLOW_RTOL*max(abs(a),abs(b))


def bind_observation(observation, time_s, held_pressures, checkpoint_sha):
    """Reject clocks, pressure commands, or checkpoints from a different fork."""
    p = vector(held_pressures,2)
    require(math.isfinite(time_s) and time_s>0
            and observation["time_s"]==time_s
            and np.array_equal(vector(observation["held_pressure_pa"],2),p)
            and sha256(observation["checkpoint_sha256"])==sha256(checkpoint_sha),
            "native observation source/time/pressure binding mismatch")
    require(observation["checkpoint_unchanged"] is True
            and observation["no_time_advance"] is True
            and observation["native_coupled_restart_qualified"] is False
            and len(observation["ports"])==2, "invalid native observation receipt")
    models = tuple(ElasticPort.from_observation(row) for row in observation["ports"])
    for model,row,command in zip(models,observation["ports"],p):
        require(abs(float(row["pressure_pa"])-command)
                <= 2e-12*max(model.beta,abs(command),abs(model.offset)),
                "observed pressure differs from held command")
        require(close_flow(model.inward(command),float(row["inward_flow_m3_s"])),
                "held characteristic anchor does not replay")
    return models


def independent_inward(row,p):
    """Re-evaluate the wall/characteristic law in observed-state increments."""
    w = row["wall_parameters"]
    A0,beta,rho = (float(w[k]) for k in
                  ("face_reference_area_m2","face_beta_pa","density_kg_m3"))
    Aold = float(row["area_m2"])
    r0 = math.sqrt(Aold/A0)
    # Use the verified immutable pressure law, not a history/star value.
    r = 1+(p-float(w["external_pressure_pa"])-float(w["diastolic_pressure_pa"]))/beta
    require(math.isfinite(r) and r>0, "independent radius outside positive branch")
    cold,c = math.sqrt(beta*r0/(2*rho)), math.sqrt(beta*r/(2*rho))
    u = float(row["outward_flow_m3_s"])/Aold + 4*(cold-c)
    require(abs(u)<c, "independent subcritical branch exceeded")
    q = -A0*r*r*u
    require(math.isfinite(q), "nonfinite independent port flow")
    return q


def independent_junctions(fixture,time_s,storage,ports,cap_outward,pressures):
    p = vector(pressures,3)
    cap = vector(cap_outward,2)
    q0 = zero_algebraic(fixture,time_s,storage,p[[0,2]])["flow_m3_s"]
    pairs = ((-float(q0[0]),independent_inward(ports[0],p[0])),
             (independent_inward(ports[1],p[1]),-cap[0]),
             (-cap[1],float(q0[1])))
    result = {}
    for name,(a,b) in zip(NAMES,pairs):
        a,b = float(a),float(b)
        require(math.isfinite(a) and math.isfinite(b), "nonfinite junction operand")
        result[name] = {"inward_flows_m3_s":[a,b],
                        "residual_m3_s":math.fsum((a,b)),
                        "budget_m3_s":FLOW_ATOL+FLOW_RTOL*max(abs(a),abs(b))}
    return result


def solve_case(fixture,time_s,storage,observation,checkpoint_sha,held_pressures,
               cap_outward,radii):
    held = vector(held_pressures,3)
    storage = vector(storage,3)
    require(np.all(storage>0), "nonpositive candidate storage")
    radii = tuple(float(x) for x in radii)
    require(bool(radii) and all(math.isfinite(x) and x>0 for x in radii)
            and all(a<b for a,b in zip(radii,radii[1:])),
            "strictly increasing positive pressure budgets required")
    inlet,outlet = bind_observation(observation,time_s,held[:2],checkpoint_sha)
    z = zero_algebraic(fixture,time_s,storage,held[[0,2]])
    ring = FrozenRing(inlet,outlet,float(z["pressure_pa"][3]),float(z["pressure_pa"][4]),
                      fixture["proximal_resistance_pa_s_m3"],
                      fixture["distal_resistance_pa_s_m3"],tuple(cap_outward))
    source = independent_junctions(fixture,time_s,storage,observation["ports"],
                                   cap_outward,held)
    results = []
    for radius in radii:
        answer = ring.solve(held,radius)
        for name in NAMES:
            expected = source[name]["inward_flows_m3_s"]
            actual = answer["held_junctions"][name]["inward_flows_m3_s"]
            require(all(close_flow(a,b) for a,b in zip(actual,expected)),
                    "independent held junction disagrees with solver")
        answer["independent_candidate_junctions"] = None
        if answer["frozen_3d_flow_closure"]:
            p = answer["candidate_pressures_pa"]
            audit = independent_junctions(fixture,time_s,storage,observation["ports"],
                                          cap_outward,p)
            passed = all(abs(row["residual_m3_s"])<=row["budget_m3_s"] for row in audit.values())
            if not passed:
                # Do not allow a near-threshold solver result to escape an
                # independent physical gate; record the rejected residuals only.
                answer.update(frozen_3d_flow_closure=False,
                              candidate_pressures_pa=None,candidate_junctions=None,
                              independent_gate_rejection=audit)
            else:
                answer["independent_candidate_junctions"] = audit
                answer["pressure_change_pa"] = [float(a-b) for a,b in zip(p,held)]
        results.append(answer)
    return {"time_s":float(time_s),"checkpoint_sha256":checkpoint_sha,
            "independent_held_junctions":source,"pressure_budget_sweep":results,
            "native_coupled_restart_qualified":False}
