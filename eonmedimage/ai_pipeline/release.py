"""Local research release ledger with independent stage checkers.

The ledger does not authorize medical deployment or manufacture a pass
for a missing artifact. No patient artifacts are copied or uploaded.
"""
import json
from pathlib import Path
from ..exchange.bundle import digest
from .evidence import check_evidence
from .solver_qualification import check_handoff
from .qualification import check_review_chain
from .multiscale_handoff import check_multiscale

def audit_release(spec):
    if not isinstance(spec,dict) or set(spec)!={"schema","required","stages"} or spec["schema"]!="eonmedimage.ai.release.v1":
        raise ValueError("explicit local release specification required")
    required=spec["required"]; stages=spec["stages"]
    if not isinstance(required,list) or not required or len(set(required))!=len(required) or not isinstance(stages,dict):
        raise ValueError("unique required stage list and stage map required")
    results={}
    for name in required:
        if name not in stages:
            results[name]={"passed":False,"state":"MISSING"}; continue
        try:
            s=stages[name]
            kind=s["kind"]
            if kind=="evidence" and set(s)=={"kind","path","require_reference"}:
                r=check_evidence(s["path"])
                if type(s["require_reference"]) is not bool: raise ValueError("explicit reference requirement")
                passed=r["passed"] and (not s["require_reference"] or r["ground_truth_sha256"] is not None)
                receipt=Path(s["path"])/"manifest.json"
            elif kind=="review-chain" and set(s)=={"kind","original","reviewed"}:
                check_review_chain(s["original"],s["reviewed"]); passed=True
                receipt=Path(s["reviewed"])/"manifest.json"
            elif kind=="handoff" and set(s)=={"kind","evidence","path"}:
                check_handoff(s["evidence"],s["path"]); passed=True
                receipt=Path(s["path"])/"ai_handoff.json"
            elif kind=="multiscale" and set(s)=={"kind","evidence","path"}:
                check_multiscale(s["evidence"],s["path"]); passed=True
                receipt=Path(s["path"])/"manifest.json"
            else: raise ValueError("unsupported independent checker")
            results[name]={"passed":bool(passed),"receipt_sha256":digest(receipt),"checker":kind}
        except Exception as exc:
            results[name]={"passed":False,"state":"FAILED","error_type":type(exc).__name__}
    return {"schema":"eonmedimage.ai.release.receipt.v1","passed":all(v["passed"] for v in results.values()),
            "stages":results,"scope":"only explicitly required engineering gates; no clinical or regulatory certification"}
