"""Independent characteristic and finite-volume audit of traced 1D windows."""
import math

import numpy as np

from .finite_window_pressure_jacobian import array, positive, require


def within(a,b,atol,rtol,label):
    a,b=np.asarray(a,float),np.asarray(b,float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.all(abs(a-b)<=atol+rtol*np.maximum(abs(a),abs(b))),label)


def port_flux(port, pressure, inlet):
    """Reconstruct pressure-controlled flux from the actual Hancock face.

    The native geometric constants and reconstructed interior state are
    observed operands. This is not an independent FV predictor solver.
    """
    require(type(inlet) is bool and port["node"]==(1 if inlet else 2),
            "wrong pressure-window port identity")
    ai,a0,beta,rho=(positive(port[k],k) for k in
                   ("interior_area_m2","face_reference_area_m2","beta_pa","rho_kg_m3"))
    q,p_ext,p_dia,p=map(float,(port["interior_axial_flow_m3_s"],
                             port["external_pressure_pa"],port["diastolic_pressure_pa"],pressure))
    require(all(math.isfinite(x) for x in (q,p_ext,p_dia,p)),"nonfinite face operands")
    sign=-1. if inlet else 1.
    ri=math.sqrt(ai/a0)
    rr=1.+(p-p_ext-p_dia)/beta
    require(rr>0 and math.isfinite(rr),"nonpositive elastic radius")
    a=a0*rr*rr
    ci=math.sqrt(beta*ri/(2*rho))
    c=math.sqrt(beta*rr/(2*rho))
    ui=sign*q/ai
    u=ui+4*(ci-c)
    require(abs(ui)<ci and abs(u)<c,"non-subcritical pressure characteristic")
    flow=a*u
    scale=2e-12*a*max(ci,c)
    require(math.isfinite(flow) and math.isfinite(scale),"nonfinite characteristic flux")
    star_area=positive(port["star_area_m2"],"star area")
    within(star_area,a,2e-12*a0,0.,"native star area mismatch")
    within(sign*port["star_axial_flow_m3_s"],flow,scale,0.,"native star flow mismatch")
    within(port["native_outward_flow_m3_s"],flow,scale,0.,"native port flux mismatch")
    wall=p_ext+p_dia+beta*(math.sqrt(star_area/a0)-1.)
    pressure_tol=1e-8*max(1.,abs(p))
    within(port["native_pressure_pa"],wall,pressure_tol,0.,"native wall pressure mismatch")
    within(port["native_pressure_pa"],p,pressure_tol,0.,"native command mismatch")
    return flow,scale,wall,(a0,beta,rho,p_ext,p_dia)


def audit_window(source, final, rows, receipt, pressure_pa, duration):
    p=array(pressure_pa,(2,),"held pressures")
    t=positive(source["time_s"],"source clock")
    h=positive(duration,"window duration")
    end=t+h
    require(math.isfinite(end) and end>t and receipt["start_s"]==t
            and receipt["duration_s"]==h and receipt["end_s"]==end
            and receipt["state"]=="ACCEPTED" and receipt["substeps"]==len(rows)
            and 0<len(rows)<=10000 and np.array_equal(receipt["pressure_pa"],p)
            and all(receipt[k] is True for k in ("source_unchanged","endpoint_restore_exact","source_restore_exact")),
            "native 1D receipt identity mismatch")
    dx=positive(source["dx_m"],"FV cell spacing")
    a=np.asarray(source["area_m2"],float)
    require(a.ndim==1 and len(a)>=4 and np.isfinite(a).all() and np.all(a>0),"invalid FV source")
    volume=lambda x: math.fsum(float(v)*dx for v in x)
    v0=volume(a)
    v=v0
    within(source["volume_m3"],v0,1e-18,1e-10,"source FV inventory mismatch")
    within(receipt["volume_before_m3"],v0,1e-18,1e-10,"native source inventory mismatch")
    limit=positive(source["max_dt_s"],"source CFL limit")
    sums=[];works=[];scales=[];wall_ids=None;diagnostics=[]
    clock=t
    for row in rows:
        dt=positive(row["dt_s"],"native substep")
        remaining=end-clock
        wanted=min(remaining,.5*limit)
        target=end if wanted>=remaining else clock+wanted
        require(row["start_s"]==clock and dt==wanted and row["end_s"]==target
                and clock<target<=end and len(row["ports"])==2,
                "adaptive native substep grid mismatch")
        audited=[port_flux(port,p[k],k==0) for k,port in enumerate(row["ports"])]
        ids=tuple(x[3] for x in audited)
        if wall_ids is None:
            wall_ids=ids
        require(ids==wall_ids,"native face law changed in pressure window")
        outward=np.array([x[0] for x in audited])
        budget=np.array([x[1] for x in audited])
        a=array(row["end_area_m2"],a.shape,"native FV endpoint area")
        require(np.all(a>0),"nonpositive FV area")
        after=volume(a)
        residual=math.fsum([after,-v,*(dt*outward)])
        require(abs(residual)<=1e-18+1e-10*max(v,after),
                "independent FV substep inventory mismatch")
        sums.append(dt*outward)
        works.append(dt*outward*np.array([x[2] for x in audited]))
        scales.append(dt*budget)
        diagnostics.append({"start_s":clock,"end_s":target,"dt_s":dt,
                            "outward_flow_m3_s":outward.tolist(),
                            "inventory_residual_m3":residual})
        clock=target
        v=after
        limit=positive(row["next_limit_s"],"next CFL limit")
    require(clock==end and final["time_s"]==end and final["native_step"]==source["native_step"]+len(rows)
            and final["max_dt_s"]==limit and final["dt_s"]==rows[-1]["dt_s"]
            and final["dx_m"]==dx and final["label"]==source["label"]
            and np.array_equal(final["area_m2"],a),"final checkpoint/trace mismatch")
    last=rows[-1]["ports"]
    require(np.array_equal(final["terminal_stars"][:4],
                           [last[0]["star_area_m2"],last[1]["star_area_m2"],
                            last[0]["star_axial_flow_m3_s"],last[1]["star_axial_flow_m3_s"]]),
            "final checkpoint terminal stars mismatch")
    within(final["volume_m3"],v,1e-18,1e-10,"final checkpoint inventory mismatch")
    within(receipt["volume_after_m3"],v,1e-18,1e-10,"native final inventory mismatch")
    total=lambda xs: np.array([math.fsum(float(x[j]) for x in xs) for j in range(2)])
    out=total(sums)
    work=total(works)
    propagated=total(scales)
    ports=receipt["native_ports"]
    require(len(ports)==2 and [x["node"] for x in ports]==[1,2],"native port receipt ordering mismatch")
    native=array([x["outward_m3"] for x in ports],(2,),"native outward volume")
    within(native,out,1e-18,1e-9,"native/independent window flux mismatch")
    within([x["outward_work_j"] for x in ports],work,1e-18,1e-9,"native/independent pressure work mismatch")
    within([x["mean_pressure_pa"] for x in ports],p,1e-6,1e-8,"native mean pressure mismatch")
    within(receipt["native_total_outward_m3"],math.fsum(native),1e-18,1e-10,"native total flux mismatch")
    residual=math.fsum([v,-v0,*out])
    bound=1e-18+1e-10*max(v0,v)
    require(abs(residual)<=bound and abs(float(receipt["native_volume_residual_m3"]))<=bound,
            "independent FV window inventory mismatch")
    within(receipt["native_volume_residual_m3"],residual,1e-18+math.fsum(propagated),0.,
           "native and independent FV volume residual differ")
    scale=(1e-18+1e-9*np.maximum(abs(native),abs(out))+propagated)/h
    mean=-out/h
    require(np.isfinite(scale).all() and np.isfinite(mean).all(),"nonfinite window response")
    return {"mean_inward_flow_m3_s":mean.tolist(),"comparison_budget_m3_s":scale.tolist(),
            "independent_inward_volume_m3":(-out).tolist(),"independent_outward_work_j":work.tolist(),
            "inventory_residual_m3":residual,"inventory_budget_m3":bound,
            "wall_parameters":[list(x) for x in wall_ids],"substeps":diagnostics}
