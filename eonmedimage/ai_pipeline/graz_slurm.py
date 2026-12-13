"""Read-only Slurm accounting reconciliation for the frozen Graz study.

Operator-supplied job IDs and accounting exports are not proof of job
ownership or freshness. Never submit, cancel, retry, clear locks, infer,
or publish research data from this module.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from .graz_execution import STAGES, _plan, stage_status

SCHEMA = "eonmedimage.ai.graz-slurm-jobs.v1"
ACTIVE = frozenset(("PENDING", "RUNNING", "CONFIGURING", "COMPLETING",
                    "SUSPENDED", "RESIZING", "REQUEUED", "REQUEUE_HOLD",
                    "REQUEUE_FED", "SIGNALING", "STAGE_OUT", "STOPPED"))
FAILED = frozenset(("BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED",
                    "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT",
                    "REVOKED", "SPECIAL_EXIT"))
LOCKS = ("ORCHESTRATION.lock", "DATA.lock", "TRAIN.lock", "EVAL.lock")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("expected a regular local evidence file")
    return p.read_bytes()


def _unique_pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique_pairs)


def _jobs(jobs):
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError("explicit submitted stage/job mapping required")
    if set(jobs) != set(STAGES[:len(jobs)]):
        raise ValueError("job mapping must be a contiguous submitted stage prefix")
    if any(not isinstance(j, str) or not re.fullmatch(r"[1-9][0-9]*", j)
           for j in jobs.values()):
        raise ValueError("single-cluster numeric Slurm job IDs required")
    if len(set(jobs.values())) != len(jobs):
        raise ValueError("duplicate Slurm job ID")
    return {s: jobs[s] for s in STAGES if s in jobs}


def register_jobs(plan, plan_sha256, jobs, destination):
    """Record an operator-reported submission prefix without overwriting."""
    _plan(plan, plan_sha256)
    jobs = _jobs(jobs)
    record = {"schema": SCHEMA, "plan_sha256": plan_sha256, "jobs": jobs}
    raw = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False)
           + "\n").encode("utf-8")
    path = Path(destination)
    # Exclusive creation: no adoption or replacement of an older receipt.
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return {"receipt_sha256": _sha(raw), "registered_stages": list(jobs),
            "state": "OPERATOR_REPORTED_NOT_SCHEDULER_VERIFIED"}


def parse_accounting(raw, jobs):
    """Parse sacct -n -P -o JobIDRaw,State%40,ExitCode.

    Only exact allocation IDs are used; step rows and unrelated jobs cannot
    stand in for missing allocations. Duplicate allocation rows are ambiguous.
    An unknown or truncated state never implies completion or retry safety.
    """
    jobs = _jobs(jobs)
    wanted = {job: stage for stage, job in jobs.items()}
    rows = {}
    for line in raw.decode("utf-8", errors="strict").splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) != 3:
            raise ValueError("expected exactly three parsable2 accounting fields")
        job, state, exit_code = (field.strip() for field in fields)
        if job not in wanted:
            continue
        stage = wanted[job]
        if stage in rows:
            raise ValueError("ambiguous duplicate allocation row")
        # Slurm may render CANCELLED with a uid. Never expose that uid.
        if re.fullmatch(r"CANCELLED by [0-9]+", state):
            state = "CANCELLED"
        if not re.fullmatch(r"[0-9]+:[0-9]+", exit_code):
            raise ValueError("invalid allocation exit code")
        status, signal = map(int, exit_code.split(":"))
        if state == "COMPLETED":
            outcome = "EXIT_ZERO" if status == signal == 0 else "EXIT_NONZERO"
        elif state in ACTIVE:
            outcome = "ACTIVE_OR_TRANSITIONAL"
        elif state in FAILED:
            outcome = "TERMINAL_FAILURE_REPORTED"
        else:
            outcome = "UNKNOWN_STATE"
            state = "UNRECOGNIZED"
        rows[stage] = {"job_id": job, "scheduler_state": state,
                       "exit_status": status, "exit_signal": signal,
                       "outcome": outcome}
    return {s: rows.get(s, {"job_id": jobs[s], "outcome": "NOT_IN_SNAPSHOT"})
            if s in jobs else {"outcome": "NO_REGISTERED_ID"} for s in STAGES}


def _recommend(scheduler, artifact, locks):
    # Conservative precedence: a lock or an apparently active allocation
    # is not a reason to steal the lock, even if valid artifacts exist.
    outcome = scheduler["outcome"]
    if locks or outcome == "ACTIVE_OR_TRANSITIONAL":
        return "HOLD_ACTIVE_OR_LOCKED"
    if outcome in ("NO_REGISTERED_ID", "NOT_IN_SNAPSHOT", "UNKNOWN_STATE"):
        return "HOLD_CONFIRM_SCHEDULER"
    if outcome != "EXIT_ZERO":
        return "INSPECT_FAILED_ALLOCATION_AND_PRESERVE_OUTPUTS"
    if artifact == "ARTIFACTS_CHECKED":
        return "ARTIFACTS_CHECKED_NO_RERUN"
    if artifact == "RESULT_PRESENT_REQUIRES_INDEPENDENT_AUDIT":
        return "RUN_EXISTING_VERIFY_ONLY_AUDIT"
    return "HOLD_EXIT_ZERO_WITHOUT_VERIFIED_ARTIFACTS"


def audit_accounting(plan, plan_sha256, receipt, receipt_sha256, accounting):
    """Join a supplied accounting snapshot with read-only artifact checks."""
    _, root, _ = _plan(plan, plan_sha256)
    raw = _read(receipt)
    if _sha(raw) != receipt_sha256:
        raise ValueError("job receipt identity differs")
    record = _json(raw)
    if (not isinstance(record, dict)
            or set(record) != {"schema", "plan_sha256", "jobs"}
            or record["schema"] != SCHEMA
            or record["plan_sha256"] != plan_sha256):
        raise ValueError("job receipt does not bind this plan")
    jobs = _jobs(record["jobs"])
    snapshot = _read(accounting)
    scheduler = parse_accounting(snapshot, jobs)
    before = [k for k in LOCKS if (root/k).exists() or (root/k).is_symlink()]
    artifacts = stage_status(plan, plan_sha256)["stages"]
    after = [k for k in LOCKS if (root/k).exists() or (root/k).is_symlink()]
    locks = sorted(set(before + after))
    stages = {}
    for stage in STAGES:
        artifact = artifacts[stage]["state"]
        stages[stage] = {"scheduler": scheduler[stage],
                         "artifact_state": artifact,
                         "recommendation": _recommend(scheduler[stage], artifact, locks)}
    return {"schema": "eonmedimage.ai.graz-slurm-audit.v1",
            "plan_sha256": plan_sha256, "receipt_sha256": receipt_sha256,
            "accounting_sha256": _sha(snapshot), "observed_locks": locks,
            "stages": stages,
            "scope": "local snapshot only; no ownership/freshness, retry authorization or scientific qualification"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("register")
    r.add_argument("plan")
    r.add_argument("plan_sha256")
    r.add_argument("jobs_json")
    r.add_argument("receipt")
    a = sub.add_parser("audit")
    a.add_argument("plan")
    a.add_argument("plan_sha256")
    a.add_argument("receipt")
    a.add_argument("receipt_sha256")
    a.add_argument("accounting")
    args = p.parse_args()
    if args.command == "register":
        result = register_jobs(args.plan, args.plan_sha256,
                               _json(_read(args.jobs_json)), args.receipt)
    else:
        result = audit_accounting(args.plan, args.plan_sha256, args.receipt,
                                  args.receipt_sha256, args.accounting)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
