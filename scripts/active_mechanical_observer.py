"""Independent P1 kinetic energy/angular momentum and BE support work.

Endpoint integral observations, not a discrete full-system balance. Fluid
uses current volume, solid uses reference mass. Do not infer missing
pressure/traction, dissipation or substep operands from phase endpoints.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from active_evidence_review import verify,_payload,_json
from active_cycle_audit import load_states
from active_torsion_audit import joined_reference
from active_reference_modal import face_operators
from active_interface_observer import volume_ratios,conn
from eonmedimage.exchange.bundle import digest


def p1_moments(reference,current,velocity,cells,density,*,reference_mass,center):
    ref,x,u=[np.asarray(z,float) for z in (reference,current,velocity)]
    center=np.asarray(center,float)
    if (ref.ndim!=2 or ref.shape[1]!=3 or x.shape!=ref.shape or u.shape!=ref.shape
        or not all(np.isfinite(z).all() for z in (ref,x,u,center))
        or center.shape!=(3,) or not math.isfinite(density) or density<=0):
        raise ValueError("finite P1 fields and positive density required")
    cells=conn(cells,4,len(ref))
    ratio=volume_ratios(ref,x,cells)
    a=ref[cells];v=u[cells];p=x[cells]-center
    vol=np.abs(np.linalg.det(a[:,1:]-a[:,:1]))/6
    m=density*vol*(1. if reference_mass else ratio)
    # P1 consistent mass: integral N_i N_j = V*(1+delta_ij)/20.
    # Current coordinates and velocity are both P1 on the chosen cell.
    vs=v.sum(axis=1);ps=p.sum(axis=1)
    kinetic=np.sum(m/40*(np.sum(vs*vs,axis=1)+np.sum(v*v,axis=(1,2))))
    momentum=np.sum(m[:,None]/4*vs,axis=0)
    angular=np.sum(m[:,None]/20*(np.cross(ps,vs)+np.cross(p,v).sum(axis=1)),axis=0)
    return {"mass_kg":float(m.sum()),"kinetic_j":float(kinetic),
            "linear_momentum_kg_m_s":momentum.tolist(),
            "angular_momentum_kg_m2_s":angular.tolist()}


def support_endpoint(H,d,v,k,c):
    d,v=np.asarray(d,float).ravel(),np.asarray(v,float).ravel()
    H=np.asarray(H,float)
    if (H.shape!=(len(d),len(d)) or v.shape!=d.shape or
        not all(np.isfinite(z).all() for z in (H,d,v)) or
        not np.isfinite([k,c]).all() or min(k,c)<0):
        raise ValueError("finite reference support operands required")
    force=-H@(k*d+c*v)
    return {"spring_j":float(.5*k*d@H@d),
            "dissipation_w":float(c*v@H@v),
            "power_on_solid_w":float(v@force)}


def be_support_interval(H,d0,d1,v1,k,c,dt):
    if not math.isfinite(dt) or dt<=0:raise ValueError("positive BE interval required")
    d0,d1,v1=[np.asarray(z,float).ravel() for z in (d0,d1,v1)]
    end=support_endpoint(H,d1,v1,k,c)
    old=support_endpoint(H,d0,v1,k,c)
    delta=d1-d0
    jump=delta-dt*v1
    artificial=float(.5*k*delta@H@delta)
    # W + Delta E + dt*D + (k/2)||Delta d||_H^2 = 0 for BE.
    defect=dt*(end["power_on_solid_w"]+end["dissipation_w"])+end["spring_j"]-old["spring_j"]+artificial
    return {"max_be_displacement_defect_m":float(np.max(abs(jump))),
            "support_work_j":dt*end["power_on_solid_w"],
            "physical_damping_loss_j":dt*end["dissipation_w"],
            "spring_change_j":end["spring_j"]-old["spring_j"],
            "be_spring_numerical_loss_j":artificial,
            "support_identity_defect_j":float(defect)}


def audit(archive,expected_sha=None):
    archive=Path(archive)
    receipt=verify(archive,expected_manifest_sha256=expected_sha)
    root,res=archive/"inputs",archive/"results"
    import meshio
    f=_json(root/"fixture.json");spec=_json(root/"ale/reviewed-spec.json")
    support=f.get("circumferential_support")
    if not support or support.get("reviewed") is not True or support["axis"]!=0:
        raise ValueError("reviewed circumferential fixture required")
    mf,ms=meshio.read(root/"ale/fluid.msh"),meshio.read(root/"ale/solid.msh")
    fp,sp=mf.points,ms.points
    ft,st=mf.get_cells_type("tetra"),ms.get_cells_type("tetra")
    if len(sp)>256:
        raise ValueError("reference support observer limited to 256 solid nodes")
    sf=ms.get_cells_type("triangle")[ms.get_cell_data("gmsh:physical","triangle")==14]
    center=np.asarray(support["center_lps_m"],float)
    N,T=face_operators(sp,sf,0,center)
    normal=spec["wall_supports"][0]
    supports=(("normal",N,normal["stiffness"],normal["damping"]),
              ("circumferential",T,support["stiffness_pa_m"],support["damping_pa_s_m"]))
    joined,si=joined_reference(root)
    accepted=receipt["accepted_complete_cycles"]
    states,names,_=load_states(res,{**f,"cycles":accepted},
                              _json(root/"native/cardio1d.yaml"),len(joined))
    idx={n:i for i,n in enumerate(names)}
    def field(ids,kind,components):
        return states[:,[idx[f"3d.node.{int(i)+1}.{kind}.{c}"] for i in ids for c in components]].reshape(len(states),len(ids),len(components))
    fi=np.arange(len(fp))
    u,dm=field(fi,"physical",range(3)),field(fi,"physical",range(4,7))
    d,v=field(si,"solid_d",range(3)),field(si,"physical",range(7,10))
    counts={}
    for line in (res/"ledger.jsonl").read_text().splitlines():
        row=json.loads(line);p=row["phase_index"]
        counts[p]=counts.get(p,0)+1
    rows=[];skipped=0;previous_time=None
    for i in range(len(states)):
        t=f["period_s"]*((i+1)/f["phases"])
        row={"phase_index":i+1,"time_s":t,
             "fluid":p1_moments(fp,fp+dm[i],u[i],ft,spec["physics"]["density"],reference_mass=False,center=center),
             "solid":p1_moments(sp,sp+d[i],v[i],st,spec["physics"]["solid_density"],reference_mass=True,center=center),
             "support":{name:support_endpoint(H,d[i],v[i],k,c) for name,H,k,c in supports}}
        # Previous phase endpoint is not sufficient for a multi-window
        # phase. Do not synthesize the unavailable intermediate state.
        if i and counts.get(i+1)==1:
            row["support_be_interval"]={name:be_support_interval(H,d[i-1],d[i],v[i],k,c,t-previous_time) for name,H,k,c in supports}
        else:
            skipped+=1;row["support_be_interval"]=None
        rows.append(row);previous_time=t
    if digest(archive/"manifest.json")!=receipt["manifest_sha256"] or _payload(archive)!=_json(archive/"manifest.json")["files"]:
        raise ValueError("archive changed during mechanical observation")
    return {"schema":"eonmedimage.active-mechanical-observation","version":1,
            "archive_manifest_sha256":receipt["manifest_sha256"],
            "periodic_converged":receipt["full_state_periodic_converged"],
            "moment_center_lps_m":center.tolist(),
            "be_intervals_observed":len(rows)-skipped,"be_intervals_unavailable":skipped,
            "complete_energy_angular_momentum_balance_verified":False,
            "scope":"endpoint P1 integrals and one-window reference support identity; excludes full fluid/solid/coupler energy and angular momentum exchange, constrained reactions and missing substeps",
            "phases":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("--expected-manifest-sha256")
    a=p.parse_args();print(json.dumps(audit(a.archive,a.expected_manifest_sha256),indent=2,allow_nan=False))
