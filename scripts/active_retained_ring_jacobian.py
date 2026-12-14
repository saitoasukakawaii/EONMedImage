"""Rebuild the actual three-domain Jacobian from pinned native artifacts.

No native executable is called. Each 0D/1D flux is reconstructed from
the raw trial states; each 3D flux is integrated again from native HDF5.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from active_evidence_review import _inventory, _json
from active_perturbation_probe_audit import verify_prior
from active_3d_pressure_response_audit import stage, audit
from active_window_jacobian_screen import read_record
from native_1d_fork.audit import split_adapter, wrap_adapter
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.low_dimensional_state import outer_payload, zero_state, one_state
from eonmedimage.exchange.native_0d_pressure_response import audit_trace, substep_times
from eonmedimage.exchange.finite_window_pressure_jacobian import (
    AMPS, PORT_MAP, array, assemble_ring, digest_string, paired_screen, require)
from eonmedimage.exchange.window_ring_newton import evaluate_ring, source_key

OUTER="31222c2eb2fd212308d8768322a38a407d2b81281f72fac9ef9be5bd72d48bbe"
GENERATION="2d2e591cfda9054bad68acc2f6ed514d159fc6ca863db12e0b8741e18dc80516"
ZERO_MANIFEST="98bce7b2326a1f78a8f564fe827014939e2aa5473a5d780e1501aab53a7dcf68"
THREE_MANIFEST="654a7cbe3463ca1cd1775d5010c17589fec9d715db1ad4cb280bbbdf34fa0041"
ATOL,RTOL=1e-12,.05


def manifest(root, schema, expected):
    files=_inventory(root)
    require(files["manifest.json"]==digest_string(expected),"untrusted native manifest")
    require(_json(root/"manifest.json")=={"schema":schema,"version":1,
            "files":{k:v for k,v in files.items() if k!="manifest.json"}},"native package inventory mismatch")
    return _json(root/"report.json")


def agree(a,b,label,scale=0.):
    x,y=np.asarray(a,float),np.asarray(b,float)
    require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
            and np.all(abs(x-y)<=64*np.finfo(float).eps*np.maximum(np.maximum(abs(x),abs(y)),scale)),
            "retained replay mismatch: "+label)


def audit_low(prior, artifact, domain, anchor, p, payload, evidence, expected):
    # Import 1D only when the corresponding qualified native producer is
    # available. PR unit tests do not depend on unmerged #99.
    if domain=="1D":
        from eonmedimage.exchange.native_1d_pressure_response import audit_window
    tag=domain.lower()
    root=artifact/f"native-{tag}-pressure-output"
    schema=f"eonmedimage.retained-native-{tag}-pressure-response"
    report=manifest(root,schema,expected)
    record=_json(root/"record.json")
    t,h=anchor[2:]
    local=p[list(PORT_MAP[domain])]
    require(report["schema"]==schema and report["version"]==1
            and report["record"]==record and report["source_unchanged"] is True
            and report["native_dae_qualified"] is False
            and report["native_coupled_restart_qualified"] is False
            and report["source_generation_files"]==evidence["generation_files"]
            and report["source_generation"]==evidence["accepted_generation"]
            and record["domain"]==domain and source_key(record)==anchor
            and record["held_pressure_pa"]==local.tolist()
            and set(report["cases"])==set(AMPS),"native low-dimensional source mismatch")
    f=_json(prior/"active-evidence/fixture.json")
    if domain=="0D":
        path=root/"source.txt"
        require(path.read_text(encoding="utf-8")==payload[0]
                and digest(path)==report["source_payload_sha256"],"0D source bytes mismatch")
        source=zero_state(payload[0],f,t,p)
        times=substep_times(t,h,f["max_0d_substep_s"])
    else:
        cfg=_json(prior/"active-evidence/native/cardio1d.yaml")
        policy,native=split_adapter(payload[1])
        require((root/"source-adapter.txt").read_text(encoding="utf-8")==payload[1]
                and (root/"source-native.txt").read_text(encoding="utf-8")==native
                and digest(root/"source-adapter.txt")==report["source_adapter_sha256"]
                and digest(root/"source-native.txt")==report["source_native_sha256"],"1D source bytes mismatch")
        source=one_state(payload[1],cfg,t)
    samples={}
    for arm,delta in AMPS.items():
        command=local+np.asarray(delta)
        agree([float(x) for x in (root/(arm+".txt")).read_text().split()],
              [t,h,*command],"trial command")
        out=root/arm
        receipt=_json(out/"receipt.json")
        stored=report["cases"][arm]
        require(receipt==stored["receipt"],"raw and recorded native receipt mismatch")
        if receipt["state"]=="NATIVE_TRIAL_REJECTED":
            require(set(_inventory(out))=={"receipt.json"}
                    and receipt["source_unchanged"] is True,"rejected trial exposes state")
            samples[arm]=None
            continue
        require(receipt["state"]=="ACCEPTED" and receipt["source_unchanged"] is True
                and receipt["start_s"]==t and receipt["duration_s"]==h
                and receipt["end_s"]==t+h and np.array_equal(receipt["pressure_pa"],command),
                "native accepted trial identity mismatch")
        if domain=="0D":
            require(receipt["rollback_exact"] is True and receipt["trace_endpoint_exact"] is True
                    and receipt["substeps"]==len(times)-1,"native 0D rollback/trace missing")
            paths=[out/f"step-{i}.txt" for i in range(1,len(times))]
            require((out/"macro-final.txt").read_bytes()==paths[-1].read_bytes()
                    and set(_inventory(out))=={"receipt.json","macro-final.txt",*(x.name for x in paths)},
                    "0D final checkpoint mismatch")
            p2=p.copy();p2[[0,2]]=command
            endpoints=[zero_state(x.read_text(encoding="utf-8"),f,ti,p2)
                       for x,ti in zip(paths,times[1:])]
            checked=audit_trace(f,source,endpoints,h,command,receipt["native_inward_m3"])
        else:
            require(set(_inventory(out))=={"receipt.json","final.txt","substeps.jsonl"},
                    "1D endpoint trace inventory mismatch")
            rows=[json.loads(x) for x in (out/"substeps.jsonl").read_text().splitlines()]
            require([x["node"] for x in receipt["native_ports"]]==[1,2],"wrong 1D port ordering")
            end_policy=[*policy[:3],*(format(-x["outward_work_j"],".17g") for x in receipt["native_ports"])]
            final=one_state(wrap_adapter(end_policy,(out/"final.txt").read_text(encoding="utf-8")),cfg,t+h)
            checked=audit_window(source,final,rows,receipt,command,h)
        for name in ("mean_inward_flow_m3_s","comparison_budget_m3_s","independent_inward_volume_m3"):
            agree(checked[name],stored["independent_audit"][name],domain+" "+name,1e-14)
        samples[arm]={"pressure_pa":command.tolist(),
                      "mean_inward_flow_m3_s":checked["mean_inward_flow_m3_s"],
                      "comparison_budget_m3_s":checked["comparison_budget_m3_s"]}
    screen=paired_screen(samples,local,absolute_tolerance=ATOL,relative_tolerance=RTOL)
    require(screen["screen_passed"] is True and record["screen"]["screen_passed"] is True,
            "low-dimensional native derivative not qualified")
    agree(screen["qualified_mean_flow_jacobian"],record["screen"]["qualified_mean_flow_jacobian"],
          domain+" screen",1e-12)
    return {**record,"screen":screen},samples["base"]


def audit_three(prior,artifact):
    # Verify the producer manifest and the retained generation identities
    # before copying anything. Rebuild the HDF5 audit in detached scratch.
    record=read_record(prior,artifact,THREE_MANIFEST,ATOL,RTOL)
    old=_json(artifact/"pressure-output/report.json")
    with tempfile.TemporaryDirectory(prefix="medimg-ring-replay-") as tmp:
        work=Path(tmp)/"work"
        stage(prior,work)
        for row in old["cases"].values():
            if row["state"]=="ACCEPTED":
                rel=row["generation"]
                target=work/rel
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copytree(artifact/"retained-work"/rel,target)
        fresh=audit(prior,work,artifact/"pressure-output")
    samples={}
    for arm,delta in AMPS.items():
        row=fresh["cases"][arm]
        if row["state"]=="NATIVE_TRIAL_REJECTED":
            samples[arm]=None;continue
        independent=array(row["independent_inward_flow_m3_s"],(2,),"recomputed cap flux")
        agree(independent,old["cases"][arm]["independent_inward_flow_m3_s"],"3D cap replay",1e-14)
        native=-array([x["outward_flow_m3_s"] for x in row["ports"]],(2,),"native cap flow")
        samples[arm]={"pressure_pa":row["pressure_pa"],"mean_inward_flow_m3_s":independent.tolist(),
                      "comparison_budget_m3_s":(1e-14+1e-9*np.maximum(abs(native),abs(independent))).tolist()}
    screen=paired_screen(samples,record["held_pressure_pa"],absolute_tolerance=ATOL,relative_tolerance=RTOL)
    require(screen["screen_passed"] is True and record["screen"]["screen_passed"] is True,
            "3D native derivative not qualified")
    agree(screen["qualified_mean_flow_jacobian"],record["screen"]["qualified_mean_flow_jacobian"],"3D screen",1e-12)
    return {**record,"screen":screen},samples["base"]


def run(prior,zero,one,three,one_manifest,dest):
    inputs=tuple(Path(x).resolve() for x in (prior,zero,one,three))
    prior,zero,one,three=inputs
    dest=Path(dest).absolute()
    require(not dest.exists() and not dest.is_symlink() and
            not any(dest.resolve().is_relative_to(x) for x in inputs),"new detached assembly output required")
    before=[_inventory(x) for x in inputs]
    evidence=verify_prior(prior)
    outer=prior/"active-window/checkpoint.txt"
    generation=hashlib.sha256(json.dumps(evidence["generation_files"],
        sort_keys=True,separators=(",",":")).encode()).hexdigest()
    t,p,payload=outer_payload(outer.read_text(encoding="utf-8"))
    require(digest(outer)==OUTER and generation==GENERATION and t==evidence["dt_s"],
            "wrong common accepted source")
    anchor=(OUTER,GENERATION,t,t)
    records={};baseline={}
    for domain,artifact,expected in (("0D",zero,ZERO_MANIFEST),("1D",one,one_manifest),
                                      ("3D",three,THREE_MANIFEST)):
        record,sample=(audit_three(prior,artifact) if domain=="3D" else
                       audit_low(prior,artifact,domain,anchor,p,payload,evidence,expected))
        require(source_key(record)==anchor and sample is not None,"unqualified baseline")
        records[domain]=record
        baseline[domain]={"domain":domain,"time_level":"finite_window_mean","flow_orientation":"inward_positive",
                          "source_outer_sha256":OUTER,"source_generation_sha256":GENERATION,
                          "start_s":t,"duration_s":t,"held_pressure_pa":sample["pressure_pa"],
                          "state":"ACCEPTED","evidence_sha256":expected,
                          "mean_inward_flow_m3_s":sample["mean_inward_flow_m3_s"],
                          "comparison_budget_m3_s":sample["comparison_budget_m3_s"]}
    result=assemble_ring(records,p)
    base=evaluate_ring(baseline,p,anchor)
    require(np.array_equal(base["residual_m3_s"],result["mean_flow_residual_m3_s"]),
            "joint baseline differs from assembly")
    require([_inventory(x) for x in inputs]==before,"retained inputs mutated")
    dest.mkdir(parents=True)
    report={"schema":"eonmedimage.retained-native-ring-jacobian","version":1,
            "assembly":result,"baseline":baseline,"records":records,"baseline_residual":base,
            "source_unchanged":True,"native_runs_performed":0}
    dump_json(dest/"report.json",report)
    dump_json(dest/"manifest.json",{"schema":report["schema"],"version":1,"files":_inventory(dest)})
    return {"assembly":result,"baseline_residual":base,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("prior","zero","one","three","destination"):p.add_argument(key,type=Path)
    p.add_argument("--one-manifest",required=True)
    a=p.parse_args()
    print(json.dumps(run(a.prior,a.zero,a.one,a.three,a.one_manifest,a.destination),indent=2,allow_nan=False))
