"""Manufactured positive and negative cross-receipt regression cases."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_ring_cross_receipt as gate


def fixture():
    anchor = dict(source_outer_sha256=gate.OUTER, source_generation_sha256=gate.GENERATION,
                  duration_s=gate.H)
    p = np.array([.1, .2, .3])
    J, R = np.zeros((3, 3)), np.zeros(3)
    records, baseline, domains = {}, {}, {}
    for i, (d, ix) in enumerate(gate.PORTS.items()):
        j = np.array([[-2., .4], [.3, -3.]]) * (i+1) * 1e-7
        q = np.array([.1, -.2]) * (i+1) * 1e-7
        J[np.ix_(ix, ix)] += j
        R[ix] += q
        row = dict(**anchor, start_s=gate.H, domain=d, time_level="finite_window_mean",
                   flow_orientation="inward_positive", held_pressure_pa=p[ix].tolist())
        records[d] = {**row, "screen": dict(screen_passed=True,
                      qualified_mean_flow_jacobian=j.tolist(), base_mean_inward_flow_m3_s=q.tolist())}
        baseline[d] = dict(**row, state="ACCEPTED", evidence_sha256=gate.MANIFESTS[d],
                           mean_inward_flow_m3_s=q.tolist())
        domains[d] = dict(arms=9, manifest_files=[65, 65, 78][i], half_jacobian=j.tolist())
    cond = float(np.linalg.cond(J))
    a = dict(**anchor, start_s=gate.H, end_s=2*gate.H, held_pressure_pa=p.tolist(),
             mean_flow_jacobian_m3_s_pa=J.tolist(), mean_flow_residual_m3_s=R.tolist(),
             condition_number=cond, native_coupled_restart_qualified=False,
             instantaneous_jacobian_qualified=False)
    primary = dict(schema=gate.PRIMARY, version=1, source_unchanged=True, native_runs_performed=0,
                   records=records, baseline=baseline, assembly=a,
                   baseline_residual={"residual_m3_s": R.tolist()})
    independent = dict(**anchor, schema=gate.INDEPENDENT, version=1, native_runs_performed=0,
                       nonlinear_closure_qualified=False, native_restart_qualified=False,
                       archive_sha256=gate.ARCHIVES.copy(), producer_manifest_sha256=gate.MANIFESTS.copy(),
                       domains=domains, jacobian_m3_s_pa=J.tolist(), residual_m3_s=R.tolist(),
                       condition_number=cond, first_linearized_candidate_pa=(p+np.linalg.solve(J,-R)).tolist())
    return primary, independent


def test_agreement_is_not_native_closure():
    result = gate.review(*fixture())
    assert result["cross_receipt_agreement"] is True
    assert result["retained_arms_reviewed"] == 27
    assert result["native_runs_performed"] == 0
    assert result["nonlinear_closure_qualified"] is result["native_restart_qualified"] is False


@pytest.mark.parametrize("path,value", [
    (("source_outer_sha256",), "0"*64),
    (("domains", "0D", "arms"), 8),
    (("producer_manifest_sha256", "1D"), "0"*64),
    (("domains", "1D", "half_jacobian", 0, 1), 0.),
    (("jacobian_m3_s_pa", 0, 2), 0.),
    (("residual_m3_s", 0), 0.),
    (("first_linearized_candidate_pa", 1), 1.),
    (("native_restart_qualified",), True),
    (("condition_number",), float("inf")),
])
def test_reject_inconsistent_independent_report(path, value):
    p, i = fixture()
    cursor = i
    for k in path[:-1]:
        cursor = cursor[k]
    cursor[path[-1]] = value
    with pytest.raises(ValueError):
        gate.review(p, i)


def test_primary_port_sign_mismatch():
    p, i = fixture()
    p["baseline"]["0D"]["flow_orientation"] = "outward_positive"
    with pytest.raises(ValueError):
        gate.review(p, i)


def test_file_manifest_and_duplicate_key(tmp_path):
    p, i = fixture()
    root = tmp_path / "primary"
    root.mkdir()
    report = root / "report.json"
    report.write_text(json.dumps(p))
    (root / "manifest.json").write_text(json.dumps(dict(schema=gate.PRIMARY, version=1,
         files={"report.json": gate.sha(report.read_bytes())})))
    other = tmp_path / "independent.json"
    other.write_text(json.dumps(i))
    assert gate.run(root, other)["cross_receipt_agreement"]
    report.write_text(json.dumps(p) + " ")
    with pytest.raises(ValueError, match="manifest"):
        gate.run(root, other)
    other.write_text('{"schema": 1, "schema": 2}')
    with pytest.raises(ValueError, match="duplicate"):
        gate.read(other)
