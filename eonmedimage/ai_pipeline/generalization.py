"""Independent site/scanner-stratified metrics without failed-case censoring."""
import json
from pathlib import Path
import numpy as np
from .dataset import load_manifest
from .evidence import check_evidence
from .contracts import fingerprint


def evaluate_sites(manifest,site_spec,cohort_dir,*,min_groups_per_stratum,
                   min_mean_dice,min_positive_groups_per_class=1):
    if (type(min_groups_per_stratum)is not int or min_groups_per_stratum<1
            or type(min_positive_groups_per_class)is not int or min_positive_groups_per_class<1
            or not np.isfinite(min_mean_dice) or not 0<=min_mean_dice<=1):
        raise ValueError("explicit stratum gates required")
    cases=load_manifest(manifest)
    rows=json.loads(Path(site_spec).read_text())
    if set(rows)!={c.id for c in cases}:
        raise ValueError("metadata must cover exactly the declared dataset")
    development={"site":set(),"scanner":set()}
    strata={}
    for c in cases:
        r=rows[c.id]
        if set(r)!={"site","scanner"} or any(not isinstance(r[k],str) or not r[k] for k in r):
            raise ValueError("explicit nonidentifying site/scanner categories required")
        for field in development:
            if c.split!="test":
                development[field].add(r[field])
            else:
                strata.setdefault((field,r[field]),[]).append(c)
    evidence={}; failures=[]; expected_model=None; expected_config=None
    for c in cases:
        if c.split!="test":
            continue
        try:
            image,ref=c.load()
            pack=Path(cohort_dir)/c.id
            if (pack/"review.json").exists():
                raise ValueError("reviewed labels cannot qualify prediction")
            report=check_evidence(pack)
            run=json.loads((pack/"run.json").read_text())
            cfg=json.loads((pack/"configuration.json").read_text())
            identity=(cfg,run["device_requested"],report["policy"])
            if (run.get("parent_evidence_sha256") is not None
                    or report["input_sha256"]!=fingerprint(image)
                    or report["ground_truth_sha256"]!=fingerprint(ref)):
                raise ValueError("cohort identity mismatch")
            if expected_model is None:
                expected_model=run["model"]; expected_config=identity
            if run["model"]!=expected_model or identity!=expected_config:
                raise ValueError("mixed model, configuration or evaluation policy")
            scores={k:m["dice"] for k,m in report["metrics"].items()}
            positive={str(k) for k in run["model"]["labels"] if np.any(ref.data==k)}
            evidence[c.id]={"scores":scores,"positive":positive,"gate":report["passed"]}
            # A valid but poor prediction contributes its actual score.
            if not report["passed"]:
                failures.append({"case":c.id,"state":"CASE_GATE_FAILED"})
        except Exception as exc:
            failures.append({"case":c.id,"state":"MISSING_OR_INVALID_EVIDENCE",
                             "error_type":type(exc).__name__})
    summary=[]
    required=[str(k) for k in expected_model["labels"]] if expected_model else []
    for (field,name),cs in sorted(strata.items()):
        missing=[c.id for c in cs if c.id not in evidence]
        failed=[c.id for c in cs if c.id in evidence and not evidence[c.id]["gate"]]
        means={}; coverage={}
        for k in required:
            group_scores={}; positive=set(); undefined=0
            for c in cs:
                if c.id not in evidence:
                    continue
                row=evidence[c.id]
                if k in row["positive"]:
                    positive.add(c.group)
                v=row["scores"].get(k)
                if v is None:
                    undefined+=1
                else:
                    group_scores.setdefault(c.group,[]).append(v)
            # Never present a complete-cohort mean from missing cases.
            means[k]=(float(np.mean([np.mean(x) for x in group_scores.values()]))
                      if not missing and group_scores else None)
            coverage[k]={"scored_groups":len(group_scores),
                         "reference_positive_groups":len(positive),
                         "undefined_both_absent_cases":undefined}
        groups=len({c.group for c in cs})
        passed=(bool(required) and not missing and not failed
                and groups>=min_groups_per_stratum
                and all(means[k] is not None and means[k]>=min_mean_dice
                        and coverage[k]["reference_positive_groups"]>=min_positive_groups_per_class
                        for k in required))
        summary.append({"stratum":field,"category":name,"groups":groups,"cases":len(cs),
                        "checked_cases":len(cs)-len(missing),"missing_cases":missing,
                        "case_gate_failed":failed,"class_mean_dice":means,"class_coverage":coverage,
                        "unseen_in_development":name not in development[field],"passed":passed})
    return {"strata":summary,"failures":failures,
            "passed":bool(summary) and not failures and all(x["passed"] for x in summary),
            "scope":"patient-group-weighted held-out agreement; failed scores retained, missing evidence blocks means; metadata not independently authenticated"}
