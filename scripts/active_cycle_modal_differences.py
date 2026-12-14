"""Offline phase-matched axial cycle-difference diagnostics.

Successive unperturbed beats are not independent perturbed trajectories.
The reported ratios and projections are descriptive observations, not
Floquet multipliers or a derivative of the native return map.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from active_cycle_audit import load_states, phase_comparison
from active_torsion_audit import joined_reference, rigid_projection
from active_evidence_review import verify, _json, _payload
from eonmedimage.exchange.bundle import digest


def compare_cycles(points, displacement, velocity, phases, axis, period):
    x = np.asarray(points, float)
    d, v = np.asarray(displacement, float), np.asarray(velocity, float)
    if (x.ndim != 2 or x.shape[1] != 3 or len(x) < 4
            or d.shape != v.shape or d.ndim != 3 or d.shape[1:] != x.shape
            or not all(np.isfinite(a).all() for a in (x,d,v))
            or type(phases) is not int or phases < 2 or len(d)%phases
            or len(d)//phases < 3 or type(axis) is not int or axis not in (0,1,2)
            or not math.isfinite(period) or period <= 0):
        raise ValueError("three complete finite matched beats required")
    # Reuse the existing independent small-angle six-mode observer.
    # Its centered reference is identical for both displacement and velocity.
    theta = rigid_projection(x,d)["rotation_rad"][:,axis].reshape(-1,phases)
    omega = rigid_projection(x,v)["rotation_rad"][:,axis].reshape(-1,phases)
    dtheta, domega = np.diff(theta,axis=0),np.diff(omega,axis=0)
    # Normalize angular-rate difference by the period, not by an arbitrary
    # per-case amplitude. Keep displacement and rate quantities separate.
    rows=[]
    for i in range(len(dtheta)):
        delta=np.column_stack((dtheta[i],period*domega[i]))
        norm=float(np.linalg.norm(delta)/np.sqrt(phases))
        row={"older_beat":i+1,"newer_beat":i+2,
             "angle_difference_rms_rad":float(np.sqrt(np.mean(dtheta[i]**2))),
             "angular_rate_difference_rms_rad_s":float(np.sqrt(np.mean(domega[i]**2))),
             "period_scaled_modal_difference_rms":norm,
             "peak_angle_difference_rad":float(np.max(abs(dtheta[i]))),
             "peak_difference_phase":int(np.argmax(abs(dtheta[i])))+1,
             "observed_norm_ratio":None,"observed_signed_projection_ratio":None,
             "observed_difference_cosine":None}
        if i:
            prev=np.column_stack((dtheta[i-1],period*domega[i-1]))
            pnorm=float(np.linalg.norm(prev))
            cnorm=float(np.linalg.norm(delta))
            # Exact zero or subnormal denominator is undefined, not infinite
            # amplification. Never introduce a tuned noise floor.
            if pnorm > np.sqrt(np.finfo(float).tiny):
                row["observed_norm_ratio"]=cnorm/pnorm
                row["observed_signed_projection_ratio"]=float(np.sum(prev*delta)/pnorm**2)
                if cnorm > np.sqrt(np.finfo(float).tiny):
                    row["observed_difference_cosine"]=float(np.clip(
                        np.sum(prev*delta)/(pnorm*cnorm),-1.,1.))
        rows.append(row)
    return {"axis":axis,"period_s":period,"phase_count":phases,
            "cycles":len(theta),"comparisons":rows,
            "scope":"observed successive-beat modal differences; no perturbation derivative or Floquet inference"}


def audit(archive, expected_sha=None):
    archive=Path(archive)
    evidence=verify(archive,expected_manifest_sha256=expected_sha)
    root,res=archive/"inputs",archive/"results"
    f=_json(root/"fixture.json")
    accepted=evidence["accepted_complete_cycles"]
    points,si=joined_reference(root)
    states,names,_=load_states(res,{**f,"cycles":accepted},
                              _json(root/"native/cardio1d.yaml"),len(points))
    idx={name:i for i,name in enumerate(names)}
    def field(kind,components):
        cols=[idx[f"3d.node.{int(i)+1}.{kind}.{c}"] for i in si for c in components]
        return states[:,cols].reshape(len(states),len(si),3)
    d=field("solid_d",range(3));v=field("physical",range(7,10))
    axis=f.get("circumferential_support",{}).get("axis",0)
    out=compare_cycles(points[si],d,v,f["phases"],axis,f["period_s"])
    periodic=phase_comparison(states,names,f["phases"],f["periodic_relative"],
                              f["stable_comparisons_required"])
    if digest(archive/"manifest.json")!=evidence["manifest_sha256"] or _payload(archive)!=_json(archive/"manifest.json")["files"]:
        raise ValueError("archive changed during cycle observation")
    return {"schema":"eonmedimage.active-cycle-modal-differences","version":1,
            "archive_manifest_sha256":evidence["manifest_sha256"],
            "existing_full_state_periodic_gate":periodic,
            "modal_diagnostics":out,"floquet_qualified":False}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("--expected-manifest-sha256")
    a=p.parse_args();print(json.dumps(audit(a.archive,a.expected_manifest_sha256),indent=2,allow_nan=False))
