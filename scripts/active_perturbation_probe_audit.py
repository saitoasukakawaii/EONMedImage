"""Independent audit of retained native first-window forks and paired propagation.

Reads actual HDF5 fields, original accepted phase/ledger, and raw new phase
observations. A one-window response is not a Floquet multiplier.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil

import numpy as np

from active_cycle_audit import channel_floor,expected_channels
from active_cycle_resume import _gen_files,_files,_safe
from active_native_discrete_audit import audit_first_window
from active_torsion_audit import joined_reference
from eonmedimage.exchange.bundle import digest
from eonmedimage.exchange.coupling_ledger import audit_ledger

ARMS=("base","plus","minus","plus-half","minus-half")


def read_json(p):
    if p.is_symlink() or not p.is_file():raise ValueError("missing safe JSON")
    return json.loads(p.read_text(encoding="utf-8"))


def verify_prior(prior):
    prior=Path(prior).resolve()
    recorded=read_json(prior/"axial-audit.json")
    actual=audit_first_window(prior/"active-evidence",prior/"accepted-trial",prior/"active-window",1)
    if recorded.get("schema")!="eonmedimage.native-first-window-axial-audit" or not actual["axial_action"]["passed"]:
        raise ValueError("source native action evidence not qualified")
    for k in ("source_inputs","accepted_generation","generation_files","segment_files","diagnostic_files","dt_s","ranks"):
        if actual[k]!=recorded[k]:raise ValueError("source receipt identity mismatch: "+k)
    return actual


def stage_prior(prior,work):
    prior,work=Path(prior).resolve(),Path(work).absolute()
    report=verify_prior(prior)
    if work.exists() or work.is_symlink() or work.resolve().is_relative_to(prior):
        raise ValueError("new scratch workspace required")
    work.mkdir(parents=True)
    rel=report["accepted_generation"]
    target=work/rel;target.parent.mkdir(parents=True)
    shutil.copytree(prior/"accepted-trial"/rel,target)
    if _gen_files(work,rel,1,report["dt_s"])!=report["generation_files"]:
        raise ValueError("copied source generation mismatch")
    return {"source_generation":rel,"generation_files":report["generation_files"],
            "source_receipt_sha256":digest(prior/"axial-audit.json")}


def h5_state(work,relative,t,nodes,nrows):
    import h5py
    work=Path(work)
    files=_gen_files(work,relative,1,t)
    with h5py.File(_safe(work/relative/"state_rank0.h5",work),"r") as h:
        if set(h.keys())!={"metadata","clock","physical","solid_displacement","reduced","rigid"}:
            raise ValueError("unexpected native BE checkpoint fields")
        if any(not isinstance(h.get(k,getlink=True),h5py.HardLink) for k in h.keys()):
            raise ValueError("unsafe checkpoint links")
        out={k:h[k][...] for k in h.keys()}
    expected={"metadata":(9,),"clock":(2,),"physical":(10*nodes,),
              "solid_displacement":(3*nodes,),"reduced":(nrows,),"rigid":(2,)}
    if any(out[k].shape!=shape or not np.isfinite(out[k]).all() for k,shape in expected.items()):
        raise ValueError("invalid native checkpoint shape or field")
    meta=out["metadata"]
    if (list(meta[:3])!=[3,0,1] or int(meta[3])!=nodes or int(meta[5])!=nodes
            or out["clock"][0]!=t or out["clock"][1]<=0):
        raise ValueError("native checkpoint metadata mismatch")
    manifest=(work/relative/"manifest").read_text().split()
    if int(manifest[2])!=int(meta[8]):raise ValueError("native checkpoint step mismatch")
    out["physical"]=out["physical"].reshape(nodes,10)
    out["solid_displacement"]=out["solid_displacement"].reshape(nodes,3)
    return out,files


def expected_impulse(source,points,node_ids,fluid_ids,solid_ids,mapping,omega):
    """Current-coordinate rigid rotation; exact same velocity alias on both sides."""
    if not math.isfinite(omega) or abs(omega)>.01:raise ValueError("invalid reviewed impulse")
    ids=list(node_ids);points=np.asarray(points,float)
    if len(ids)!=len(points) or set(ids)!=set(range(1,len(points)+1)):
        raise ValueError("incomplete joined node identities")
    result={k:v.copy() for k,v in source.items()}
    a=source["physical"];d=source["solid_displacement"];q=source["reduced"]
    if a.shape!=(len(ids),10) or d.shape!=(len(ids),3):
        raise ValueError("invalid checkpoint velocity geometry")
    delta={}
    slots=[]
    for i,gid in enumerate(ids):
        fluid,solid=gid in fluid_ids,gid in solid_ids
        if not (fluid or solid):raise ValueError("uncovered native node")
        if fluid and solid and (not np.array_equal(a[i,:3],a[i,7:10]) or
                                np.max(abs(a[i,4:7]-d[i]))>1e-12):
            raise ValueError("inconsistent source trace")
        x=points[gid-1]+(a[i,4:7] if fluid else d[i])
        v=np.array([0.,-omega*x[2],omega*x[1]])
        for offset,active in ((0,fluid),(7,solid)):
            if not active:continue
            for c in range(3):
                column=mapping[gid,offset+c]
                if column<0:
                    if v[c]!=0. or a[i,offset+c]!=0.:raise ValueError("prescribed velocity changed")
                    continue
                if not 0<=column<len(q) or q[column]!=a[i,offset+c] or (
                    column in delta and delta[column]!=v[c]):
                    raise ValueError("invalid native velocity alias")
                delta[column]=v[c];slots.append((i,offset+c,column))
    for i,v in delta.items():result["reduced"][i]+=v
    for i,c,row in slots:result["physical"][i,c]=result["reduced"][row]
    if omega and not any(x!=0. for x in delta.values()):raise ValueError("empty velocity impulse")
    return result


def verify_impulse(source,actual,expected):
    if set(source)!=set(actual) or set(source)!=set(expected):
        raise ValueError("incomplete impulse checkpoint")
    for k in source:
        if k in ("physical","reduced"):
            unchanged=expected[k]==source[k]
            if (not np.array_equal(actual[k][unchanged],source[k][unchanged])
                or not np.allclose(actual[k][~unchanged],expected[k][~unchanged],rtol=0,atol=1e-18)):
                raise ValueError("native impulse differs from independent expected velocity map")
        elif not np.array_equal(actual[k],source[k]):
            raise ValueError("impulse modified nonvelocity checkpoint field: "+k)


def directional_response(values,names,omega):
    if set(values)!=set(ARMS) or not 0<omega<=.01:
        raise ValueError("complete paired impulse amplitudes required")
    a={k:np.asarray(v,float) for k,v in values.items()}
    if len(names)!=len(set(names)) or any(v.shape!=(len(names),) or not np.isfinite(v).all() for v in a.values()):
        raise ValueError("complete finite endpoint state required")
    scales=np.array([channel_floor(n) for n in names])
    full=(a["plus"]-a["minus"])/(2*omega)
    half=(a["plus-half"]-a["minus-half"])/omega
    even=(a["plus"]+a["minus"]-2*a["base"])/scales
    even_half=(a["plus-half"]+a["minus-half"]-2*a["base"])/scales
    norm=lambda x:float(np.linalg.norm(x))
    nf,nh=norm(full/scales),norm(half/scales)
    error=norm((full-half)/scales)
    if not np.isfinite([nf,nh,error,norm(even),norm(even_half)]).all():
        raise ValueError("nonfinite response")
    return {"channels":len(names),"full_scaled_directional_l2":nf,
            "half_scaled_directional_l2":nh,
            "scaled_difference_l2":error,
            "relative_amplitude_disagreement":error/max(nf,nh) if max(nf,nh)>0 else None,
            "full_even_defect_l2":norm(even),"half_even_defect_l2":norm(even_half),
            "scope":"two-amplitude central directional response on observed endpoint channels; no derivative tolerance or Floquet claim"}


def phase_rows(path,first,count,period,phases,native,nodes):
    records=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if len(records)!=count+1:raise ValueError("incomplete accepted phase coverage")
    h,*rows=records;names=h["channels"]
    if (h["rank"],h["ranks"],h["global_nodes"])!=(0,1,nodes) or len(names)!=len(set(names)) or set(names)!=expected_channels(native,nodes):
        raise ValueError("wrong native phase schema")
    values=[]
    for i,row in enumerate(rows,first+1):
        if row["phase_index"]!=i or row["time_s"]!=period*(i/phases) or len(row["values"])!=len(names):
            raise ValueError("misaligned phase grid")
        values.append(row["values"])
    x=np.asarray(values,float)
    if not np.isfinite(x).all():raise ValueError("nonfinite phase observation")
    return names,x


def bind_observed_h5(state,node_ids,names,row):
    lookup={n:i for i,n in enumerate(names)}
    for k,label,width in (("physical","physical",10),("solid_displacement","solid_d",3)):
        x=np.array([[row[lookup[f"3d.node.{n}.{label}.{i}"]] for i in range(width)] for n in node_ids])
        if not np.array_equal(x,state[k]):raise ValueError("phase observation differs from accepted HDF5: "+k)
    if not np.array_equal(state["rigid"],[row[lookup[f"3d.rigid.{i}"]] for i in range(2)]):
        raise ValueError("rigid state observation mismatch")


def audit(prior,work,output):
    import meshio
    prior,work,output=map(lambda p:Path(p).resolve(),(prior,work,output))
    report=verify_prior(prior)
    source=prior/"active-evidence"
    f=read_json(source/"fixture.json");native=read_json(source/"native/cardio1d.yaml")
    probe=read_json(output/"probe.json")
    first,count,phases=probe["first_phase"],probe["phase_count"],probe["phases"]
    period,omega=probe["period_s"],probe["omega_rad_s"]
    if (first!=1 or count!=1 or phases!=f["phases"] or period!=f["period_s"]
        or not math.isfinite(omega) or not 0<omega<=.01):
        raise ValueError("this retained-evidence CI audit supports the first-window continuation only")
    points,solid_map=joined_reference(source)
    fm=meshio.read(source/"ale/fluid.msh")
    node_ids=probe["node_ids"];n=len(points)
    if len(node_ids)!=n or set(node_ids)!=set(range(1,n+1)):
        raise ValueError("wrong native partition node identities")
    fluid_ids=set(range(1,len(fm.points)+1));solid_ids=set((solid_map+1).tolist())
    old_trial=(prior/"accepted-trial"/report["accepted_generation"]).parent.parent
    with (old_trial/"field_axial_step1_rank0_maps.csv").open(newline="") as h:
        raw=list(csv.DictReader(h))
    mapping={(int(row["node"]),int(row["component"])):int(row["column"]) for row in raw}
    if len(mapping)!=10*n or len(raw)!=len(mapping) or set(mapping)!={(i,c) for i in node_ids for c in range(10)}:
        raise ValueError("incomplete prior velocity alias evidence")
    nrows=max(mapping.values())+1
    with (old_trial/"field_axial_step1_rank0_rows.csv").open(newline="") as h:
        old_rows=list(csv.DictReader(h))
    if len(old_rows)!=nrows or {int(x["global_row"]) for x in old_rows}!=set(range(nrows)):
        raise ValueError("prior reduced row identity mismatch")
    t0=period*(first/phases);t1=period*((first+count)/phases)
    def snap(path,t,step):
        meta=read_json(path/"snapshot.json")
        if meta["time_s"]!=t or meta["step"]!=step or len(meta["pressure_pa"])!=3:
            raise ValueError("snapshot clock or pressure identity mismatch")
        state,files=h5_state(work,meta["generation"],t,n,nrows)
        if int(state["metadata"][8])!=step:raise ValueError("snapshot HDF5 step mismatch")
        return meta,state,files
    start,original,original_files=snap(output/"source",t0,1)
    if start["generation"]!=report["accepted_generation"] or original_files!=report["generation_files"]:
        raise ValueError("source checkpoint was replaced")
    if (output/"source/outer.txt").read_bytes()!=(prior/"active-window/checkpoint.txt").read_bytes():
        raise ValueError("source outer checkpoint differs")
    old_names,old_state=phase_rows(prior/"active-window/state_rank0.jsonl",0,1,period,phases,native,n)
    bind_observed_h5(original,node_ids,old_names,old_state[-1])
    old_q=np.array([float(row["state"]) for row in sorted(old_rows,key=lambda x:int(x["global_row"]))])
    if not np.array_equal(old_q,original["reduced"]):raise ValueError("prior reduced state differs")
    result={};endpoints={};ordered=None;generations=set()
    amps=dict(zip(ARMS,(0.,omega,-omega,omega/2,-omega/2)))
    for arm in ARMS:
        root=output/arm
        initial,actual,initial_files=snap(root/"initial",t0,1)
        if initial["pressure_pa"]!=start["pressure_pa"] or any(
            (root/"initial"/p).read_bytes()!=(output/"source"/p).read_bytes()
            for p in ("model0.txt","model1.txt")):
            raise ValueError("fork changed other domains or junction pressures")
        if arm=="base":
            if initial["generation"]!=start["generation"]:raise ValueError("baseline did not reuse accepted generation")
        elif initial["generation"]==start["generation"] or initial["generation"] in generations:
            raise ValueError("fork reused mutable generation")
        generations.add(initial["generation"])
        expected=expected_impulse(original,points,node_ids,fluid_ids,solid_ids,mapping,amps[arm])
        verify_impulse(original,actual,expected)
        final,state,final_files=snap(root/"final",t1,2)
        if final["generation"] in generations or final["generation"]==start["generation"]:
            raise ValueError("propagated arm reused generation")
        generations.add(final["generation"])
        if not np.array_equal(state["metadata"][:-1],original["metadata"][:-1]):
            raise ValueError("propagation changed mesh/physics identity")
        names,values=phase_rows(root/"state_rank0.jsonl",first,count,period,phases,native,n)
        bind_observed_h5(state,node_ids,names,values[-1])
        lookup={name:i for i,name in enumerate(names)}
        if final["pressure_pa"]!=[float(values[-1,lookup[f"junction.p.{i}"]]) for i in range(3)]:
            raise ValueError("final pressure snapshot mismatch")
        keep=sorted(name for name in names if not name.startswith("port.mean_q."))
        if ordered is None:ordered=keep
        if ordered!=keep:raise ValueError("different observed endpoint channels")
        endpoints[arm]=values[-1,[lookup[name] for name in keep]]
        records=[json.loads(line) for line in (root/"ledger.jsonl").read_text().splitlines()]
        if len(records)!=count or any((row["phase_index"],row["t0"],row["t1"],row["rejected"])!=(first+i,t0,t1,0) for i,row in enumerate(records,1)):
            raise ValueError("unmatched accepted ledger")
        ledger=audit_ledger(records,domain_ports={"0D":[0,1],"1D":[0,1],"3D":[0,1]},
            junctions=f["junctions"],abs_volume_m3=5e-13,abs_pressure_pa=1e-8,
            abs_work_j=1e-12,storage_abs_m3=1e-11,storage_relative=.03)
        if not ledger["passed"] or ledger["max_errors"]["global_drift_m3"]>f["max_global_inventory_drift_m3"]:
            raise ValueError("perturbation ledger failed")
        # Each recorded mean flow is an integrated volume divided by the
        # accepted interval; it is not a state component of the return map.
        flows=[p["inward_volume_m3"]/(t1-t0) for dom in ("0D","1D","3D") for p in records[0]["domains"][dom]["ports"]]
        if not np.allclose(flows,[values[-1,lookup[f"port.mean_q.{i}"]] for i in range(6)],rtol=1e-10,atol=1e-14):
            raise ValueError("phase mean flow mismatch")
        result[arm]={"omega_rad_s":amps[arm],"initial_generation":initial["generation"],
                     "final_generation":final["generation"],"initial_files":initial_files,
                     "final_files":final_files,"ledger":ledger}
    end,unchanged,end_files=snap(output/"source-after",t0,1)
    if end!=start or end_files!=original_files or _files(output/"source")!=_files(output/"source-after"):
        raise ValueError("original accepted source changed")
    if any(not np.array_equal(original[k],unchanged[k]) for k in original):
        raise ValueError("original native state changed")
    return {"schema":"eonmedimage.native-axial-perturbation-probe","version":1,
            "source_receipt_sha256":digest(prior/"axial-audit.json"),
            "source_generation_files":original_files,
            "source_phase":first,"propagated_phases":count,"arms":result,
            "directional_response":directional_response(endpoints,ordered,omega),
            "probe_files":_files(output),"source_unchanged":True,
            "floquet_qualified":False,"scope":"single-rank native first-window continuation; no periodic return-map or clinical stability qualification"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("stage");s.add_argument("prior",type=Path);s.add_argument("work",type=Path)
    a=sub.add_parser("audit");a.add_argument("prior",type=Path);a.add_argument("work",type=Path);a.add_argument("output",type=Path)
    v=p.parse_args();out=stage_prior(v.prior,v.work) if v.cmd=="stage" else audit(v.prior,v.work,v.output)
    print(json.dumps(out,indent=2,allow_nan=False))
