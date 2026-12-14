"""Fail-closed, local research-readiness audit over existing study artifacts.

Never trains, infers, remeshes, solves, publishes a release or approves
clinical use. Data provenance and prospective gate selection remain
operator responsibilities.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import re

from ..exchange.bundle import digest
from .native_pair import archive_pair,verify_archive

SCHEMA="eonmedimage.ai.research-readiness.v1"
STAGES=("sam","vista","graz","transfer","ensemble","downstream")


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _sha(value):
    if not isinstance(value,str) or not re.fullmatch(r"[0-9a-f]{64}",value):
        raise ValueError("externally saved SHA256 required")
    return value


def _pinned(path,sha):
    sha=_sha(sha)
    if digest(path)!=sha:
        raise ValueError("stored result identity differs")
    return _read(path)


def _source(entry,fields):
    if (not isinstance(entry,dict) or set(entry)!=fields|{"source_kind"}
            or entry["source_kind"] not in ("public_reference","operator_approved_patient")):
        raise ValueError("explicit nonsynthetic research provenance declaration required")
    return entry["source_kind"]


def _gates(g):
    dice=("foundation_min_dice","graz_min_dice","ensemble_min_dice")
    groups=("min_foundation_groups","min_ensemble_groups","min_downstream_groups")
    if (not isinstance(g,dict) or set(g)!=set(dice+groups+("min_calibration_coverage","max_calibrated_brier"))
            or any(type(g[k]) not in (int,float) or not math.isfinite(g[k]) or not 0<g[k]<=1
                   for k in dice+("min_calibration_coverage",))
            or type(g["max_calibrated_brier"]) not in (int,float)
            or not math.isfinite(g["max_calibrated_brier"]) or not 0<=g["max_calibrated_brier"]<=1
            or any(type(g[k]) is not int or g[k]<1 for k in groups)):
        raise ValueError("explicit positive prospective research gates required")


def _foundation(entry,backend,g):
    from .foundation_study import preflight,study
    source=_source(entry,{"spec","run","result_sha256"})
    sha=_sha(entry["result_sha256"])
    policy=_read(entry["spec"])
    # Safe local tensor/source preflight; no model forward. This can
    # need substantial host RAM for published large weights.
    check=preflight(entry["spec"])
    result=study(entry["spec"],entry["run"],verify_sha256=sha)
    backends={r["prompt_diagnostics"]["native_backend"] for r in result["cases"] if "prompt_diagnostics" in r}
    good=(check["state"]=="LOCAL_CHECKPOINT_TENSORS_CHECKED_NOT_FORWARD_QUALIFIED"
          and result["passed"] is True and backends=={backend}
          and policy["min_dice"]>=g["foundation_min_dice"]
          and result["positive_scored_groups"]>=g["min_foundation_groups"])
    return good,{"result_sha256":sha,"source_kind_declared":source,
                 "positive_scored_groups":result["positive_scored_groups"],
                 "native_backends_checked":sorted(backends),
                 "checkpoint_tensor_count":check["tensor_count"]}


def _normalize_graz(result):
    # Only operational reuse flags differ between original evaluation
    # and independent replay. Do not normalize any numerical field.
    out=copy.deepcopy(result)
    for variant in out["variants"].values():
        for row in variant["cases"]:
            row.pop("reused",None)
    return out


def _graz(entry,g):
    from .graz_study import _contract,evaluate_study
    from .graz_execution import _check_data
    if not isinstance(entry,dict) or set(entry)!={"study","result_sha256"}:
        raise ValueError("explicit existing full Graz study required")
    root=Path(entry["study"])
    if root.is_symlink() or any((root/k).exists() or (root/k).is_symlink()
                               for k in ("DATA.lock","TRAIN.lock","EVAL.lock","ORCHESTRATION.lock")):
        raise ValueError("Graz study locked or unsafe")
    path=root/"study-result.json"
    saved=_pinned(path,entry["result_sha256"])
    _,contract=_contract(root,probe=False)
    _check_data(root,contract)
    fresh=evaluate_study(root,verify_only=True)
    if digest(path)!=entry["result_sha256"] or _normalize_graz(saved)!=_normalize_graz(fresh):
        raise ValueError("independent full Graz replay differs from stored result")
    good=(fresh["case_count"]==8 and fresh["passed"] is True
          and fresh["frozen_min_dice"]>=g["graz_min_dice"])
    return good,{"result_sha256":entry["result_sha256"],"case_count":fresh["case_count"],
                 "frozen_min_dice":fresh["frozen_min_dice"],"paired_comparison_passed":fresh["paired"]["passed"]}


def _transfer(entry):
    from .resumable_ablation import status
    if not isinstance(entry,dict) or set(entry)!={"root","plan_sha256"}:
        raise ValueError("explicit frozen transfer ablation required")
    sha=_sha(entry["plan_sha256"])
    result=status(entry["root"],sha)
    good=(result["contrast"]=="transfer" and result["all_assets_checked"] is True
          and result["matched_optimizer_updates"] is True)
    receipts={}
    if result["all_assets_checked"]:
        for name in result["arms"]:
            receipts[name]=digest(Path(entry["root"])/"arms"/name/"final/receipt.json")
    return good,{"plan_sha256":sha,"arm_receipts":receipts,
                 "matched_optimizer_updates":result["matched_optimizer_updates"]}


def _ensemble(entry,g,transfer):
    from .dissection_ensemble import study
    from .dataset import load_manifest
    source=_source(entry,{"spec","run","result_sha256"})
    sha=_sha(entry["result_sha256"])
    policy=_read(entry["spec"])
    result=study(entry["spec"],entry["run"],verify_only=True,expected_sha256=sha)
    calibration=result["held_out_calibration"]
    actual_receipts={r["receipt_sha256"] for r in policy["models"]}
    expected_receipts=set(transfer.get("arm_receipts",{}).values())
    matched=bool(expected_receipts) and expected_receipts<=actual_receipts
    passed=(result["all_test_model_dice_gates_passed"] is True
            and policy["min_dice"]>=g["ensemble_min_dice"]
            and policy["min_groups"]>=g["min_ensemble_groups"]
            and all(n>=g["min_ensemble_groups"] for n in policy["min_positive_groups"].values())
            and calibration["coverage"]>=g["min_calibration_coverage"]
            and calibration["calibrated_brier_supported"] is not None
            and calibration["calibrated_brier_supported"]<=g["max_calibrated_brier"]
            and matched)
    cases={c.id:c.group for c in load_manifest(policy["evaluation_manifest"],verify=False) if c.split=="test"}
    evidence={r["case"]:{m["evidence_sha256"] for m in r["models"].values()}
              for r in result["cases"] if r["split"]=="test"}
    if set(cases)!=set(evidence):
        raise ValueError("ensemble test evidence coverage differs")
    return passed,{"result_sha256":sha,"source_kind_declared":source,"calibration_coverage":calibration["coverage"],
                   "calibrated_brier_supported":calibration["calibrated_brier_supported"],
                   "all_transfer_arms_present":matched,"test_groups":len(set(cases.values()))},cases,evidence


def _downstream_entry(entry,cases,evidence):
    from .downstream_audit import audit_downstream
    if (not isinstance(entry,dict) or set(entry)!={"case","spec","archive","archive_sha256"}
            or entry["case"] not in cases):
        raise ValueError("explicit downstream pair on a frozen ensemble test case required")
    sha=_sha(entry["archive_sha256"])
    _pinned(entry["archive"],sha)
    spec=_read(entry["spec"])
    if set(spec)!={"baseline","variant","gates"}:
        raise ValueError("invalid downstream pair spec")
    # Bind the two original predictions before loading native mesh data.
    identities={digest(Path(spec[k]["original"])/"manifest.json") for k in ("baseline","variant")}
    if len(identities)!=2 or not identities<=evidence[entry["case"]]:
        raise ValueError("downstream pair not linked to two frozen test predictions")
    result=audit_downstream(**spec)
    verify_archive(entry["archive"],sha,result)
    passed=(result["state"]=="PAIRED_NUMERICAL_HISTORY_CHECKED"
            and all(result[k]["original_gate_passed"] is True and result[k]["ground_truth_sha256"] is not None
                    for k in ("baseline","variant")))
    return passed,{"archive_sha256":sha,"group":cases[entry["case"]],"numerical_state":result["state"]}


def _downstream(entries,g,cases,evidence):
    if not isinstance(entries,list) or not entries:
        raise ValueError("explicit nonempty downstream test-case pairs required")
    if len({e["case"] for e in entries})!=len(entries):
        raise ValueError("duplicate downstream test cases")
    rows=[]
    for entry in entries:
        try:
            passed,summary=_downstream_entry(entry,cases,evidence)
            rows.append({"passed":passed,**summary})
        except Exception as exc:
            rows.append({"passed":False,"error_type":type(exc).__name__})
    groups={r["group"] for r in rows if r["passed"]}
    return all(r["passed"] for r in rows) and len(groups)>=g["min_downstream_groups"],{
        "checked_pairs":len(rows),"accepted_groups":len(groups),
        "pairs":[{k:v for k,v in r.items() if k!="group"} for r in rows]}


def audit(spec):
    sha=digest(spec)
    doc=_read(spec)
    if set(doc)!={"schema","gates","stages"} or doc["schema"]!=SCHEMA or set(doc["stages"])!=set(STAGES):
        raise ValueError("exact research readiness stage map required; use null for missing stages")
    g=doc["gates"]; _gates(g)
    inputs=doc["stages"]
    rows={}
    transfer={}; cases=None; evidence=None
    for name in STAGES:
        if inputs[name] is None:
            rows[name]={"state":"MISSING","gates_met":False}
            continue
        try:
            if name in ("sam","vista"):
                passed,summary=_foundation(inputs[name],"sam-med3d-native" if name=="sam" else "vista3d-native",g)
            elif name=="graz":
                passed,summary=_graz(inputs[name],g)
            elif name=="transfer":
                passed,summary=_transfer(inputs[name])
                transfer=summary
            elif name=="ensemble":
                passed,summary,cases,evidence=_ensemble(inputs[name],g,transfer)
            elif cases is None or evidence is None:
                rows[name]={"state":"BLOCKED_UNVERIFIED_TEST_EVIDENCE","gates_met":False}
                continue
            else:
                passed,summary=_downstream(inputs[name],g,cases,evidence)
            rows[name]={"state":"EVIDENCE_CHECKED_GATES_MET" if passed else "EVIDENCE_CHECKED_GATES_FAILED",
                        "gates_met":bool(passed),"summary":summary}
        except Exception as exc:
            rows[name]={"state":"AUDIT_FAILED","gates_met":False,"error_type":type(exc).__name__}
    if digest(spec)!=sha:
        raise ValueError("readiness spec changed during audit")
    return {"schema":SCHEMA+".receipt","spec_sha256":sha,"gates":g,"stages":rows,
            "blockers":[name for name,r in rows.items() if not r["gates_met"]],
            "all_declared_research_gates_met":all(r["gates_met"] for r in rows.values()),
            "scope":"local engineering and research evidence only; no authenticated provenance, prospective timing proof, clinical validation or release authorization"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("archive"); p.add_argument("--verify-sha256")
    a=p.parse_args(argv)
    result=audit(a.spec)
    sha=(verify_archive(a.archive,a.verify_sha256,result) if a.verify_sha256 is not None
         else archive_pair(a.archive,result))
    print(json.dumps({"archive_sha256":sha,**result},allow_nan=False))
    return 0 if result["all_declared_research_gates_met"] else 2


if __name__=="__main__":
    raise SystemExit(main())
