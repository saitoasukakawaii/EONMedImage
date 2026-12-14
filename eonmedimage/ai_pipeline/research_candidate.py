"""Research release-candidate evidence audit, never a release publisher.

Missing studies are explicit blockers. No training, inference, native
solver execution or GPU benchmark rerun is permitted by this module.
"""
import argparse
import json
import math
from pathlib import Path
import re

from ..exchange.bundle import digest
from .native_pair import archive_pair,verify_archive

SCHEMA="eonmedimage.ai.research-candidate.v1"
STAGES=("readiness","foundation_comparison","gpu_scaling","onnx","propagation")


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _pinned(path,sha):
    if (not isinstance(sha,str) or not re.fullmatch(r"[0-9a-f]{64}",sha) or digest(path)!=sha):
        raise ValueError("external receipt SHA256 differs")
    return _read(path)


def _archive(entry,fn):
    if not isinstance(entry,dict) or set(entry)!={"spec","archive","sha256"}:
        raise ValueError("explicit pinned independent audit required")
    _pinned(entry["archive"],entry["sha256"])
    result=fn(entry["spec"])
    verify_archive(entry["archive"],entry["sha256"],result)
    return result,_read(entry["spec"])


def _foundation_link(comp,ready):
    for name in ("sam","vista"):
        original=ready["stages"][name]
        if original is None or comp[name]!={k:original[k] for k in ("spec","run","result_sha256")}:
            raise ValueError("foundation comparison not tied to readiness studies")


def _propagation_link(propagation,ready):
    original=ready["stages"]["ensemble"]
    if original is None or (propagation["ensemble_spec"],propagation["ensemble_run"],
            propagation["ensemble_result_sha256"])!=(original["spec"],original["run"],original["result_sha256"]):
        raise ValueError("propagation not tied to readiness test ensemble")


def _onnx_link(spec,ready):
    original=ready["stages"]["ensemble"]
    if original is None or spec["model"] not in _read(original["spec"])["models"]:
        raise ValueError("ONNX source model not tied to independently evaluated ensemble")


def audit(spec_path):
    from . import research_readiness as rr,foundation_compare as fc,propagation_cohort as pc
    sha=digest(spec_path); d=_read(spec_path)
    if (set(d)!={"schema","gates","stages"} or d["schema"]!=SCHEMA
            or not isinstance(d["stages"],dict) or set(d["stages"])!=set(STAGES)):
        raise ValueError("exact research candidate stage map required; null for missing")
    g=d["gates"]
    if (set(g)!={"min_world_size","min_scaling_efficiency","required_onnx_provider"}
            or type(g["min_world_size"]) is not int or g["min_world_size"]<2
            or type(g["min_scaling_efficiency"]) not in (int,float)
            or not math.isfinite(g["min_scaling_efficiency"]) or not 0<g["min_scaling_efficiency"]<=1
            or g["required_onnx_provider"] not in ("cuda","tensorrt")):
        raise ValueError("explicit actual GPU and provider research requirements")
    rows={}; readiness=None
    for name in STAGES:
        e=d["stages"][name]
        if e is None:
            rows[name]={"state":"MISSING","gates_met":False}; continue
        try:
            if name=="readiness":
                r,readiness=_archive(e,rr.audit)
                passed=r["all_declared_research_gates_met"] is True
                summary={"receipt_sha256":e["sha256"],"blockers":r["blockers"]}
            elif name=="gpu_scaling":
                from . import runtime_benchmark as rb
                if set(e)!={"strong","weak"}:
                    raise ValueError("separate strong and weak receipt sets required")
                modes={}; passed=True
                for mode in ("strong","weak"):
                    r=rb.compare(e[mode])
                    if r["scaling"]!=mode or any(_pinned(v["path"],v["sha256"])["policy"]["device"]!="cuda" for v in e[mode]):
                        raise ValueError("actual CUDA benchmark receipts required")
                    # Each declared multi-rank measurement must meet
                    # the efficiency floor; no cherry-picked maximum.
                    eligible=[v for v in r["measurements"] if v["world_size"]>1]
                    passed=passed and bool(eligible) and max(v["world_size"] for v in eligible)>=g["min_world_size"] and all(
                        v["scaling_efficiency"]>=g["min_scaling_efficiency"] for v in eligible)
                    modes[mode]=r["measurements"]
                summary={"scaling":modes}
            elif readiness is None:
                rows[name]={"state":"BLOCKED_UNVERIFIED_READINESS","gates_met":False}; continue
            elif name=="foundation_comparison":
                r,p=_archive(e,fc.audit); _foundation_link(p,readiness)
                passed=r["both_study_gates_met"] is True
                summary={"receipt_sha256":e["sha256"],"statistics":r["statistics"]}
            elif name=="onnx":
                from . import onnx_parity as op
                if set(e)!={"spec","run","receipt_sha256"}:
                    raise ValueError("explicit ONNX parity artifact required")
                p=_read(e["spec"]); _onnx_link(p,readiness)
                r=op.verify(e["spec"],e["run"],e["receipt_sha256"])
                passed=(p["provider"]==g["required_onnx_provider"] and r["parity"]["passed"] is True)
                summary={"receipt_sha256":e["receipt_sha256"],"provider_node_events":r["parity"]["provider_node_events"]}
            else:
                r,p=_archive(e,pc.audit); _propagation_link(p,readiness)
                passed=r["all_declared_pair_gates_met"] is True
                summary={"receipt_sha256":e["sha256"],"groups":r["statistics"]["groups"]}
            rows[name]={"state":"EVIDENCE_CHECKED_GATES_MET" if passed else "EVIDENCE_CHECKED_GATES_FAILED",
                        "gates_met":bool(passed),"summary":summary}
        except Exception as exc:
            rows[name]={"state":"AUDIT_FAILED","gates_met":False,"error_type":type(exc).__name__}
    if digest(spec_path)!=sha:
        raise ValueError("candidate policy changed during audit")
    return {"schema":SCHEMA+".receipt","spec_sha256":sha,"gates":g,"stages":rows,
            "blockers":[k for k,v in rows.items() if not v["gates_met"]],
            "all_declared_candidate_gates_met":all(v["gates_met"] for v in rows.values()),
            "scope":"local declared research candidate evidence; not actual release publication, authenticated provenance, specialist-specific external accuracy or clinical approval"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("archive"); p.add_argument("--verify-sha256")
    a=p.parse_args(argv)
    r=audit(a.spec)
    sha=verify_archive(a.archive,a.verify_sha256,r) if a.verify_sha256 is not None else archive_pair(a.archive,r)
    print(json.dumps({"archive_sha256":sha,**r},allow_nan=False))
    return 0 if r["all_declared_candidate_gates_met"] else 2


if __name__=="__main__":
    raise SystemExit(main())
