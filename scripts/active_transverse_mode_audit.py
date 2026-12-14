"""Independent audit of new transverse velocity directions and retained axial probe.

Only a transient one-window kinematic impulse subspace is observed. The
output contains redundant physical observables, not a complete DAE tangent
space, and no eigenvalue is inferred from the restricted response.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from active_cycle_audit import channel_floor
from active_cycle_resume import _files
from active_perturbation_probe_audit import (
    audit as audit_axial,stage_prior,verify_prior,h5_state,read_json,
    phase_rows,bind_observed_h5,verify_impulse,directional_response)
from active_torsion_audit import joined_reference
from eonmedimage.exchange.bundle import digest
from eonmedimage.exchange.coupling_ledger import audit_ledger

MODES={"rotation":(1.,0.,0.),"stretch":(0.,1.,0.),
       "shear":(0.,0.,1.),"mixed":(1.,1.,1.)}
ARMS=("plus","minus","plus-half","minus-half")
AMP=.002
VELOCITY_SCALE=1e-5


def transverse_velocity(points,coefficients):
    x=np.asarray(points,float);a=np.asarray(coefficients,float)
    if x.ndim!=2 or x.shape[1]!=3 or a.shape!=(3,) or not np.isfinite(x).all() or not np.isfinite(a).all():
        raise ValueError("finite current points and three coefficients required")
    r,e,s=a
    return np.column_stack((np.zeros(len(x)),e*x[:,1]+(s-r)*x[:,2],
                            (s+r)*x[:,1]-e*x[:,2]))


def expected_transverse(source,points,node_ids,fluid_ids,solid_ids,mapping,coefficients):
    """Reconstruct the physical and reduced increments, keeping aliases once."""
    c=np.asarray(coefficients,float)
    if c.shape!=(3,) or not np.isfinite(c).all() or np.sum(abs(c))>.01:
        raise ValueError("invalid bounded transverse impulse")
    ids=list(node_ids);x=np.asarray(points,float)
    if len(ids)!=len(x) or set(ids)!=set(range(1,len(x)+1)):
        raise ValueError("invalid joined identity")
    a=source["physical"];d=source["solid_displacement"];q=source["reduced"]
    if a.shape!=(len(ids),10) or d.shape!=(len(ids),3):
        raise ValueError("invalid source fields")
    out={k:v.copy() for k,v in source.items()}
    delta={};slots=[]
    for i,gid in enumerate(ids):
        fluid,solid=gid in fluid_ids,gid in solid_ids
        if not(fluid or solid):raise ValueError("uncovered node")
        if fluid and solid and (not np.array_equal(a[i,:3],a[i,7:10]) or np.max(abs(a[i,4:7]-d[i]))>1e-12):
            raise ValueError("inconsistent source trace")
        p=x[gid-1]+(a[i,4:7] if fluid else d[i])
        v=transverse_velocity(p[None],c)[0]
        for offset,active in ((0,fluid),(7,solid)):
            if not active:continue
            for k in range(3):
                j=mapping[gid,offset+k]
                if j<0:
                    if v[k]!=0 or a[i,offset+k]!=0:raise ValueError("prescribed velocity changed")
                    continue
                if j>=len(q) or q[j]!=a[i,offset+k] or (j in delta and delta[j]!=v[k]):
                    raise ValueError("inconsistent velocity alias")
                delta[j]=v[k];slots.append((i,offset+k,j))
    if np.any(c) and not any(v!=0 for v in delta.values()):
        raise ValueError("empty transverse impulse")
    for j,v in delta.items():out["reduced"][j]+=v
    for i,k,j in slots:out["physical"][i,k]=out["reduced"][j]
    return out


def paired_columns(inputs,outputs,base,names,amplitude=AMP):
    """Compare the three-direction response and a fourth held-out mixed direction.

    Input is an independent reduced velocity-row change divided by the
    declared velocity scale. Output uses observed-channel floors; its
    singular values are metric-dependent restricted observable gains.
    """
    if set(inputs)!=set(MODES) or set(outputs)!=set(MODES) or not 0<amplitude<=.003:
        raise ValueError("complete four-mode paired evidence required")
    names=list(names)
    if len(names)!=len(set(names)):raise ValueError("duplicate observable names")
    scale=np.array([channel_floor(n) for n in names])
    b=np.asarray(base,float)
    if b.shape!=scale.shape or not np.isfinite(b).all():raise ValueError("invalid base observable")
    responses={};ins={};outs={}
    def cols(group,key,scale):
        if set(group)!=set(ARMS):raise ValueError("missing signed amplitude arm")
        v={k:np.asarray(x,float) for k,x in group.items()}
        shape=v["plus"].shape
        if len(shape)!=1 or not shape[0] or any(x.shape!=shape or not np.isfinite(x).all() for x in v.values()):
            raise ValueError("invalid paired vectors")
        return (v["plus"]-v["minus"])/(2*amplitude)/scale,(v["plus-half"]-v["minus-half"])/amplitude/scale
    for mode in MODES:
        ins[mode]=cols(inputs[mode],mode,VELOCITY_SCALE)
        outs[mode]=cols(outputs[mode],mode,scale)
        if outs[mode][0].shape!=b.shape:raise ValueError("observable dimension mismatch")
        responses[mode]=directional_response({"base":b,**outputs[mode]},names,amplitude)
    def rel(actual,expected):
        err=float(np.linalg.norm(actual-expected))
        n=max(float(np.linalg.norm(actual)),float(np.linalg.norm(expected)))
        if not math.isfinite(err+n):raise ValueError("nonfinite linearity diagnostic")
        return {"absolute_l2":err,"relative":err/n if n else None}
    independent=("rotation","stretch","shear")
    checks={}
    for i,label in enumerate(("full","half")):
        X=np.column_stack([ins[k][i] for k in independent])
        Y=np.column_stack([outs[k][i] for k in independent])
        if np.linalg.matrix_rank(X)!=3:raise ValueError("dependent native input directions")
        Q,R=np.linalg.qr(X,mode="reduced")
        C=np.linalg.solve(R.T,Y.T).T
        singular=np.linalg.svd(C,compute_uv=False)
        if not np.isfinite(singular).all():raise ValueError("nonfinite restricted response")
        checks[label]={"input_mixed_superposition":rel(ins["mixed"][i],X.sum(axis=1)),
                       "output_mixed_superposition":rel(outs["mixed"][i],Y.sum(axis=1)),
                       "input_gram":(X.T@X).tolist(),
                       "restricted_observable_singular_values":singular.tolist(),
                       "input_basis_orthogonality":float(np.linalg.norm(Q.T@Q-np.eye(3)))}
    return {"per_mode":responses,"linearity":checks,"independent_input_dimension":3,
            "input_velocity_scale_m_s":VELOCITY_SCALE,
            "output_metric":"existing channel floors on observed endpoint fields; redundant physical channels retained",
            "full_state_tangent_qualified":False,"floquet_qualified":False}


def recover_prior(prior):
    prior=Path(prior).resolve()
    actual=audit_axial(prior/"prior-evidence",prior/"retained-work",prior/"probe-output")
    receipt=read_json(prior/"perturbation-audit.json")
    for k in ("source_receipt_sha256","source_generation_files","source_phase","propagated_phases","probe_files","source_unchanged"):
        if actual[k]!=receipt[k]:raise ValueError("prior perturbation receipt identity mismatch: "+k)
    if not actual["source_unchanged"] or actual["source_phase"]!=1 or actual["propagated_phases"]!=1:
        raise ValueError("wrong retained axial continuation")
    if read_json(prior/"probe-output/probe.json")["omega_rad_s"]!=AMP:
        raise ValueError("prior amplitude not matched")
    return actual


def stage(prior,work):
    recover_prior(prior)
    return stage_prior(Path(prior)/"prior-evidence",work)


def audit(prior,work,output):
    import meshio
    prior,work,output=map(lambda p:Path(p).resolve(),(prior,work,output))
    old=recover_prior(prior)
    source_prior=prior/"prior-evidence"
    binding=verify_prior(source_prior)
    source=source_prior/"active-evidence"
    f=read_json(source/"fixture.json");native=read_json(source/"native/cardio1d.yaml")
    period,phases=f["period_s"],f["phases"];t0=period/phases;t1=period*(2/phases)
    if binding["dt_s"]!=t0:raise ValueError("source clock mismatch")
    points,si=joined_reference(source);n=len(points)
    fm=meshio.read(source/"ale/fluid.msh")
    fluid=set(range(1,len(fm.points)+1));solid=set((si+1).tolist())
    source_trial=(source_prior/"accepted-trial"/binding["accepted_generation"]).parent.parent
    with (source_trial/"field_axial_step1_rank0_maps.csv").open(newline="") as h:
        rows=list(csv.DictReader(h))
    mapping={(int(x["node"]),int(x["component"])):int(x["column"]) for x in rows}
    if len(rows)!=10*n or len(mapping)!=len(rows):raise ValueError("invalid prior physical map")
    nrows=max(mapping.values())+1
    old_root=prior/"probe-output";old_work=prior/"retained-work"
    old_probe=read_json(old_root/"probe.json")
    ids=old_probe["node_ids"]
    if len(ids)!=n or set(ids)!=set(range(1,n+1)) or set(mapping)!={(i,c) for i in ids for c in range(10)}:
        raise ValueError("invalid prior node order")
    source_meta=read_json(old_root/"source/snapshot.json")
    original,files=h5_state(old_work,source_meta["generation"],t0,n,nrows)
    if files!=binding["generation_files"]:raise ValueError("wrong retained source bytes")
    staged,staged_files=h5_state(work,source_meta["generation"],t0,n,nrows)
    if staged_files!=files or any(not np.array_equal(staged[k],original[k]) for k in original):
        raise ValueError("staged source differs")
    names0,values0=phase_rows(old_root/"base/state_rank0.jsonl",1,1,period,phases,native,n)
    keep=sorted(x for x in names0 if not x.startswith("port.mean_q."))
    def select(names,values):
        idx={x:i for i,x in enumerate(names)}
        if sorted(x for x in names if not x.startswith("port.mean_q."))!=keep:
            raise ValueError("different observed channels")
        return values[-1,[idx[x] for x in keep]]
    base=select(names0,values0)
    inp={};out={};reports={};new_generations={source_meta["generation"]}
    amplitudes=dict(zip(ARMS,(AMP,-AMP,AMP/2,-AMP/2)))
    for mode,coeff in MODES.items():
        root=old_root if mode=="rotation" else output/mode
        w=old_work if mode=="rotation" else work
        p=read_json(root/"probe.json")
        if (p["node_ids"]!=ids or p["first_phase"]!=1 or p["phase_count"]!=1
            or p["period_s"]!=period or p["phases"]!=phases or p["omega_rad_s"]!=AMP
            or (mode!="rotation" and p.get("mode")!=mode)):
            raise ValueError("unmatched mode probe metadata")
        if read_json(root/"source/snapshot.json")!=source_meta or _files(root/"source")!=_files(old_root/"source"):
            raise ValueError("mode source changed")
        if _files(root/"source-after")!=_files(root/"source"):
            raise ValueError("native source descriptor changed")
        inp[mode]={};out[mode]={};reports[mode]={}
        for arm,amp in amplitudes.items():
            d=root/arm
            initial=read_json(d/"initial/snapshot.json");final=read_json(d/"final/snapshot.json")
            if ((initial["time_s"],initial["step"],final["time_s"],final["step"])!=(t0,1,t1,2)
                or initial["pressure_pa"]!=source_meta["pressure_pa"] or any(
                    (d/"initial"/x).read_bytes()!=(root/"source"/x).read_bytes() for x in ("model0.txt","model1.txt"))):
                raise ValueError("fork altered time or other domain states")
            if mode!="rotation":
                for m in (initial,final):
                    rel=m["generation"]
                    if rel in new_generations:raise ValueError("reused new native generation")
                    new_generations.add(rel)
            a,af=h5_state(w,initial["generation"],t0,n,nrows)
            z,zf=h5_state(w,final["generation"],t1,n,nrows)
            expected=expected_transverse(original,points,ids,fluid,solid,mapping,amp*np.array(coeff))
            verify_impulse(original,a,expected)
            if (int(z["metadata"][8])!=2 or not np.array_equal(z["metadata"][:-1],original["metadata"][:-1])):
                raise ValueError("changed native physics or step identity")
            names,values=phase_rows(d/"state_rank0.jsonl",1,1,period,phases,native,n)
            bind_observed_h5(z,ids,names,values[-1])
            idx={x:i for i,x in enumerate(names)}
            if final["pressure_pa"]!=[float(values[-1,idx[f"junction.p.{i}"]]) for i in range(3)]:
                raise ValueError("native final pressure mismatch")
            records=[json.loads(x) for x in (d/"ledger.jsonl").read_text().splitlines()]
            if len(records)!=1 or (records[0]["phase_index"],records[0]["t0"],records[0]["t1"],records[0]["rejected"])!=(2,t0,t1,0):
                raise ValueError("incomplete fixed-grid propagation")
            ledger=audit_ledger(records,domain_ports={"0D":[0,1],"1D":[0,1],"3D":[0,1]},
                junctions=f["junctions"],abs_volume_m3=5e-13,abs_pressure_pa=1e-8,
                abs_work_j=1e-12,storage_abs_m3=1e-11,storage_relative=.03)
            if not ledger["passed"] or ledger["max_errors"]["global_drift_m3"]>f["max_global_inventory_drift_m3"]:
                raise ValueError("new mode conservation failed")
            q=[p["inward_volume_m3"]/(t1-t0) for dom in ("0D","1D","3D") for p in records[0]["domains"][dom]["ports"]]
            if not np.allclose(q,[values[-1,idx[f"port.mean_q.{i}"]] for i in range(6)],rtol=1e-10,atol=1e-14):
                raise ValueError("mean flow mismatch")
            inp[mode][arm]=a["reduced"]-original["reduced"]
            out[mode][arm]=select(names,values)
            reports[mode][arm]={"initial_generation":initial["generation"],"final_generation":final["generation"],
                                "initial_files":af,"final_files":zf,"ledger":ledger}
    if h5_state(work,source_meta["generation"],t0,n,nrows)[1]!=files:
        raise ValueError("original source modified")
    return {"schema":"eonmedimage.native-transverse-mode-probe","version":1,
            "prior_receipt_sha256":digest(prior/"perturbation-audit.json"),
            "source_generation_files":files,"prior_rotation_reused":True,"prior_base_reused":True,
            "new_accepted_windows":12,"source_unchanged":True,"arms":reports,
            "observations":paired_columns(inp,out,base,keep),"probe_files":_files(output),
            "scope":"three independent velocity modes and held-out mixed direction, transient one-step only"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("stage");a.add_argument("prior",type=Path);a.add_argument("work",type=Path)
    a=s.add_parser("audit");a.add_argument("prior",type=Path);a.add_argument("work",type=Path);a.add_argument("output",type=Path)
    args=p.parse_args();print(json.dumps(stage(args.prior,args.work) if args.cmd=="stage" else audit(args.prior,args.work,args.output),indent=2,allow_nan=False))
