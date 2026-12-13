import json

import pytest

from eonmedimage.ai_pipeline import graz_slurm as gs


JOBS = {"data": "101", "baseline": "102", "topology": "103", "evaluate": "104"}


def test_allocation_not_steps_and_strict_state():
    rows = gs.parse_accounting(
        b"101|COMPLETED|0:0\n102.batch|COMPLETED|0:0\n"
        b"103|CANCELLED by 1234|0:15\n104|COMPLETI+|0:0\n", JOBS)
    assert rows["data"]["outcome"] == "EXIT_ZERO"
    assert rows["baseline"]["outcome"] == "NOT_IN_SNAPSHOT"
    assert rows["topology"]["outcome"] == "TERMINAL_FAILURE_REPORTED"
    assert rows["topology"]["scheduler_state"] == "CANCELLED"
    assert rows["evaluate"]["outcome"] == "UNKNOWN_STATE"
    assert "1234" not in json.dumps(rows)


@pytest.mark.parametrize("raw", [
    b"101|COMPLETED|0:0\n101|RUNNING|0:0\n",
    b"101|COMPLETED|bad\n",
    b"101|COMPLETED|0:0|extra\n",
])
def test_malformed_or_ambiguous_accounting_rejected(raw):
    with pytest.raises(ValueError):
        gs.parse_accounting(raw, JOBS)


@pytest.mark.parametrize("jobs", [
    {}, {"baseline": "102"}, {"data": "101", "baseline": "101"},
    {"data": "101;cluster"}, {"data": 101}, {"data": "101_2"},
])
def test_invalid_job_mapping(jobs):
    with pytest.raises(ValueError):
        gs.parse_accounting(b"", jobs)


def test_receipt_binding_and_no_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "study"
    root.mkdir()
    monkeypatch.setattr(gs, "_plan", lambda *args: ({}, root, {}))
    states = {"data": "ARTIFACTS_CHECKED", "baseline": "MISSING_OR_INVALID",
              "topology": "ARTIFACTS_CHECKED",
              "evaluate": "RESULT_PRESENT_REQUIRES_INDEPENDENT_AUDIT"}
    monkeypatch.setattr(gs, "stage_status", lambda *args: {
        "stages": {s: {"state": v} for s, v in states.items()}})
    receipt = tmp_path / "jobs.json"
    plan_sha = "a"*64
    result = gs.register_jobs("plan", plan_sha, JOBS, receipt)
    sha = result["receipt_sha256"]
    original = receipt.read_bytes()
    with pytest.raises(FileExistsError):
        gs.register_jobs("plan", plan_sha, JOBS, receipt)
    assert receipt.read_bytes() == original
    accounting = tmp_path / "accounting.txt"
    accounting.write_text("101|COMPLETED|0:0\n102|COMPLETED|0:0\n"
                          "103|COMPLETED|1:0\n104|COMPLETED|0:0\n")
    audit = gs.audit_accounting("plan", plan_sha, receipt, sha, accounting)
    assert audit["stages"]["data"]["recommendation"] == "ARTIFACTS_CHECKED_NO_RERUN"
    assert audit["stages"]["baseline"]["recommendation"] == "HOLD_EXIT_ZERO_WITHOUT_VERIFIED_ARTIFACTS"
    assert audit["stages"]["topology"]["recommendation"] == "INSPECT_FAILED_ALLOCATION_AND_PRESERVE_OUTPUTS"
    assert audit["stages"]["evaluate"]["recommendation"] == "RUN_EXISTING_VERIFY_ONLY_AUDIT"
    with pytest.raises(ValueError, match="identity"):
        gs.audit_accounting("plan", plan_sha, receipt, "b"*64, accounting)
    with pytest.raises(ValueError, match="bind"):
        gs.audit_accounting("plan", "b"*64, receipt, sha, accounting)
    lock = root / "ORCHESTRATION.lock"
    lock.write_text("existing")
    locked = gs.audit_accounting("plan", plan_sha, receipt, sha, accounting)
    assert all(x["recommendation"] == "HOLD_ACTIVE_OR_LOCKED"
               for x in locked["stages"].values())
    assert lock.read_text() == "existing" and receipt.read_bytes() == original


def test_missing_partial_and_active_states():
    rows = gs.parse_accounting(b"101|RUNNING|0:0\n", {"data": "101"})
    assert rows["data"]["outcome"] == "ACTIVE_OR_TRANSITIONAL"
    assert rows["baseline"]["outcome"] == "NO_REGISTERED_ID"
    assert gs._recommend(rows["data"], "ARTIFACTS_CHECKED", []) == "HOLD_ACTIVE_OR_LOCKED"
    assert gs._recommend(rows["baseline"], "ARTIFACTS_CHECKED", []) == "HOLD_CONFIRM_SCHEDULER"
