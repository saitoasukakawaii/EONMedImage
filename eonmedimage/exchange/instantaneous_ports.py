"""Independent audit of the pinned elastic arterial spatial port observation.

The native face geometry/law constants are observed operands; this module
reconstructs terminal spatial fields and solves the pressure characteristic
algebra independently. It does not certify arbitrary 1D configurations.
"""
import math

import numpy as np


def _close(actual, expected, label, scale=0.):
    if (not all(math.isfinite(float(x)) for x in (actual,expected,scale))
            or abs(actual-expected)>2e-12*max(abs(expected),abs(scale),np.finfo(float).tiny)):
        raise ValueError("instantaneous port "+label+" differs from independent reconstruction")


def _superbee(r):
    if r<=0.:
        return 0.
    if r<=.5:
        return 2*r
    if r<=1.:
        return 1.
    k=1./3.
    return min(r,2.,2./(1.-k+(1.+k)*r))


def spatial_end_value(center, neighbour, dx, inlet):
    """Pinned terminal Superbee/MUSCL reconstruction with zero Hancock dt."""
    if (not all(math.isfinite(float(x)) for x in (center,neighbour,dx))
            or dx<=0 or type(inlet) is not bool):
        raise ValueError("invalid terminal reconstruction operands")
    dl,dr=(0.,neighbour-center) if inlet else (center-neighbour,0.)
    ratio=(2147483647. if dl>0. else -2147483647.) if abs(dr)<1e-22 else dl/dr
    phi=_superbee(ratio)
    k=1./3.
    slope=.5*phi*((1.+k)*dl+(1.-k)*dr)/dx if inlet else .5*phi*((1.-k)*dl+(1.+k)*dr)/dx
    return center+(-.5 if inlet else .5)*dx*slope


def verify_port(state, port, pressure_pa, inlet):
    """Verify one native observation against accepted FV fields and the wall law."""
    if type(inlet) is not bool or port["end"]!=("inlet" if inlet else "outlet"):
        raise ValueError("wrong instantaneous port orientation")
    if type(port["node"]) is not int or port["node"]!=(1 if inlet else 2):
        raise ValueError("wrong instantaneous port identity")
    if type(port["pressure_balanced"]) is not bool:
        raise ValueError("invalid reconstruction policy")
    area=np.asarray(state["area_m2"],float)
    flow=np.asarray(state["flow_m3_s"],float)
    if (area.ndim!=1 or len(area)<4 or flow.shape!=area.shape
            or not np.isfinite(area).all() or not np.isfinite(flow).all()
            or np.any(area<=0)):
        raise ValueError("invalid accepted FV fields")
    keys=("face_reference_area_m2","face_beta_pa","density_kg_m3",
          "reference_wave_speed_m_s","cell_reference_area_m2","cell_beta_pa",
          "neighbour_reference_area_m2","neighbour_beta_pa")
    if any(not math.isfinite(float(port[k])) or float(port[k])<=0 for k in keys):
        raise ValueError("invalid immutable native wall-law operands")
    face,beta,rho,c0,ac,bc,an,bn=(float(port[k]) for k in keys)
    pext,pdia=(float(port[k]) for k in ("external_pressure_pa","diastolic_pressure_pa"))
    dx=float(state["dx_m"])
    cell,neighbour=(0,1) if inlet else (-1,-2)
    center,next_cell=float(area[cell]),float(area[neighbour])
    if port["pressure_balanced"]:
        psi=bc*(math.sqrt(center/ac)-1.)
        pn=bn*(math.sqrt(next_cell/an)-1.)
        reconstructed=spatial_end_value(psi,pn,dx,inlet)
        rr=1.+reconstructed/beta
        if rr<=0.:
            raise ValueError("spatial wall law left positive radius branch")
        ai=face*rr*rr
    else:
        ai=spatial_end_value(center,next_cell,dx,inlet)
    qi=spatial_end_value(float(flow[cell]),float(flow[neighbour]),dx,inlet)
    if not math.isfinite(ai) or ai<=0.:
        raise ValueError("nonpositive reconstructed area")
    _close(port["interior_area_m2"],ai,"spatial area",face)
    ci=math.sqrt(beta*math.sqrt(ai/face)/(2.*rho))
    _close(port["interior_axial_flow_m3_s"],qi,"spatial flow",ai*ci)
    rr=1.+(float(pressure_pa)-pext-pdia)/beta
    if not math.isfinite(rr) or rr<=0.:
        raise ValueError("commanded pressure outside positive radius branch")
    a=face*rr*rr
    c=math.sqrt(beta*math.sqrt(a/face)/(2.*rho))
    sign=-1. if inlet else 1.
    ui=sign*qi/ai
    u=ui+4.*(ci-c)
    if abs(ui)>=ci or abs(u)>=c:
        raise ValueError("instantaneous characteristic not subcritical")
    q=a*u
    p=pext+pdia+beta*(math.sqrt(a/face)-1.)
    tangent=-rho*c*c/(a*(c-u))
    _close(port["area_m2"],a,"pressure-controlled area",face)
    _close(port["pressure_pa"],p,"pressure law",max(beta,abs(pext),abs(pdia)))
    _close(port["pressure_pa"],float(pressure_pa),"pressure command",max(beta,abs(pext),abs(pdia)))
    _close(port["wave_speed_m_s"],c,"wave speed",ci)
    _close(port["outward_flow_m3_s"],q,"outward characteristic flow",a*max(ci,c))
    _close(port["dp_doutflow_pa_s_m3"],tangent,"characteristic pressure tangent")
    observed_u=float(port["outward_flow_m3_s"])/float(port["area_m2"])
    residual=observed_u+4.*(float(port["wave_speed_m_s"])-c0)-ui-4.*(ci-c0)
    _close(residual,0.,"outgoing invariant",max(ci,c,c0))
    return {"outward_flow_m3_s":float(port["outward_flow_m3_s"]),
            "inward_flow_m3_s":-float(port["outward_flow_m3_s"]),
            "invariant_defect_m_s":residual,
            "interior_mach":abs(ui)/ci,"port_mach":abs(u)/c,
            "pressure_pa":float(port["pressure_pa"]),
            "area_m2":float(port["area_m2"]),
            "wall_parameters":{k:port[k] for k in (*keys,"external_pressure_pa",
                                                    "diastolic_pressure_pa","pressure_balanced")}}


def verify_observation(state, observation, pressures):
    if observation["time_s"]!=state["time_s"] or len(observation["ports"])!=2 or len(pressures)!=2:
        raise ValueError("instantaneous observation time or port count mismatch")
    if any(observation.get(k) is not True for k in ("checkpoint_unchanged","repeat_exact",
            "invalid_command_rejected","no_time_advance","no_trial")):
        raise ValueError("native observer transaction evidence missing")
    ports=[verify_port(state,p,q,i==0)
           for i,(p,q) in enumerate(zip(observation["ports"],pressures))]
    return {"time_s":state["time_s"],"ports":ports,
            "checkpoint_unchanged":True,"no_time_advance":True,
            "native_coupled_restart_qualified":False}
