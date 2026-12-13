"""Offline comparison of frozen native matched-study arms.

Common transient beat and independently qualified final periodic beat are
separate. Nested endpoint pressures are sampled, not interpolated; fine
phase-mean flows are conservatively averaged over coarse bins.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from active_matched_study import ARMS,check_plan,verify_arm
from active_cycle_audit import load_states
from active_torsion_audit import joined_reference

PRESSURES=tuple(f"junction.p.{i}" for i in range(3))
FLOWS=tuple(f"port.mean_q.{i}" for i in range(6))
COMMON_BEAT=3


def phase_data(values,names,phases,beat):
    a=np.asarray(values,float)
    if (a.ndim!=2 or a.shape[1]!=len(names) or len(names)!=len(set(names))
        or not np.isfinite(a).all() or type(phases)!=int or phases<2
        or len(a)%phases or type(beat)!=int or not 1<=beat<=len(a)//phases):
        raise ValueError("complete finite named beat state required")
    if not set(PRESSURES+FLOWS)<=set(names):
        raise ValueError("missing common pressure/flow channels")
    block=a[(beat-1)*phases:beat*phases]
    return {"pressure":block[:,[names.index(n) for n in PRESSURES]],
            "flow":block[:,[names.index(n) for n in FLOWS]]}


def restrict(data,target):
    p,q=np.asarray(data["pressure"],float),np.asarray(data["flow"],float)
    if (p.ndim!=2 or q.ndim!=2 or p.shape!=(len(p),len(PRESSURES))
        or q.shape!=(len(p),len(FLOWS)) or not np.isfinite(p).all()
        or not np.isfinite(q).all() or type(target)!=int or target<2 or len(p)%target):
        raise ValueError("nested complete phase grids required")
    ratio=len(p)//target
    if ratio<1:raise ValueError("no interpolation of missing phases")
    return {"pressure":p[ratio-1::ratio],
            "flow":q.reshape(target,ratio,len(FLOWS)).mean(axis=1)}


def compare(a,b):
    n=min(len(a["pressure"]),len(b["pressure"]))
    x,y=restrict(a,n),restrict(b,n)
    out={"common_phase_count":n}
    for kind,labels,units in (("pressure",PRESSURES,"Pa"),("flow",FLOWS,"m3/s")):
        d=y[kind]-x[kind]
        rms=np.sqrt(np.mean(d*d,axis=0))
        out[kind]={"units":units,"channels":{label:{
            "rms_difference":float(rms[i]),
            "max_abs_difference":float(np.max(abs(d[:,i]))),
            "signed_mean_difference":float(np.mean(d[:,i]))}
            for i,label in enumerate(labels)}}
    return out


def apparent_order(a,b,c):
    """Diagnostic difference ratio on one common grid; no asymptotic claim."""
    n=min(len(x["pressure"]) for x in (a,b,c))
    x,y,z=[restrict(v,n) for v in (a,b,c)]
    out={"common_phase_count":n,"refinement_ratio":2,
         "scope":"observed waveform difference ratio, not verified asymptotic order"}
    for kind,labels in (("pressure",PRESSURES),("flow",FLOWS)):
        d1=y[kind]-x[kind];d2=z[kind]-y[kind]
        e1=np.linalg.norm(d1,axis=0);e2=np.linalg.norm(d2,axis=0)
        rows={}
        for i,label in enumerate(labels):
            # Even a positive scalar ratio is not informative if the
            # waveform differences point in opposing directions.
            den=float(e1[i]*e2[i])
            cosine=float(d1[:,i]@d2[:,i]/den) if den>0 else None
            order=(math.log2(float(e1[i]/e2[i]))
                   if e1[i]>e2[i]>0 and cosine is not None and cosine>0 else None)
            rows[label]={"coarse_medium_l2":float(e1[i]),"medium_fine_l2":float(e2[i]),
                         "difference_cosine":cosine,"apparent_order":order}
        out[kind]=rows
    return out


def _load_arm(study,plan,name,entry):
    verified=verify_arm(study,plan,name,entry)
    root=entry/"archive/inputs";res=entry/"archive/results"
    f=json.loads((root/"fixture.json").read_text(encoding="utf-8"))
    accepted=verified["accepted_complete_cycles"]
    points,_=joined_reference(root)
    native=json.loads((root/"native/cardio1d.yaml").read_text(encoding="utf-8"))
    state,names,_=load_states(res,{**f,"cycles":accepted},native,len(points))
    transient=phase_data(state,names,f["phases"],COMMON_BEAT)
    periodic=(phase_data(state,names,f["phases"],accepted)
              if verified["full_state_periodic_converged"] else None)
    return verified,transient,periodic


def review(study,output,expected_sha=None):
    study,output=Path(study),Path(output)
    plan=check_plan(study,expected_sha)
    report={};transient={};periodic={}
    for name in ARMS:
        entry=output/"evidence"/name
        if not entry.exists() and not entry.is_symlink():
            report[name]={"state":"MISSING_COMPLETE_EVIDENCE"}
            continue
        try:
            receipt,t,p=_load_arm(study,plan,name,entry)
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
            report[name]={"state":"INVALID_EVIDENCE","reason":str(exc)}
            continue
        report[name]={"state":"VERIFIED_STABLE" if receipt["passed"] else "VERIFIED_NOT_STABLE",
                      **receipt}
        transient[name]=t
        if p is not None:periodic[name]=p
    def comparisons(pool):
        if "baseline" not in pool:return {}
        return {name:compare(pool["baseline"],value) for name,value in pool.items() if name!="baseline"}
    def sequences(pool):
        out={}
        for name,keys in (("temporal",("time-coarse","baseline","time-fine")),
                          ("axial",("baseline","axial-fine","axial-finer"))):
            if all(k in pool for k in keys):
                out[name]=apparent_order(*(pool[k] for k in keys))
            else:out[name]={"state":"INCOMPLETE_SEQUENCE"}
        return out
    from eonmedimage.exchange.bundle import digest
    return {"schema":"eonmedimage.matched-active-study-review","version":1,
            "plan_sha256":digest(study/"plan.json"),"arms":report,
            "all_frozen_arms_have_verified_evidence":len(transient)==len(ARMS),
            "all_frozen_arms_pass_existing_periodic_and_rotation_gates":
                all(report[n]["state"]=="VERIFIED_STABLE" for n in ARMS),
            "transient":{"beat":COMMON_BEAT,"comparisons":comparisons(transient),"sequences":sequences(transient)},
            "periodic":{"scope":"each arm's last independently converged full-state beat",
                        "comparisons":comparisons(periodic),"sequences":sequences(periodic)},
            "numerical_refinement_qualified":False,
            "scope":"matched observables only; axial refinement at fixed polygonal/radial mesh; no reviewed discretization error limits, coupled Floquet or clinical qualification"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--expected-sha256")
    a=p.parse_args()
    print(json.dumps(review(a.study,a.output,a.expected_sha256),indent=2,allow_nan=False))
