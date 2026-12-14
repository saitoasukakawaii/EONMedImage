"""Read-only 04L candidate evidence replay; no native or production imports."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

PORTS = {"0D": [0, 2], "1D": [0, 1], "3D": [1, 2]}
H = .00625
OUTER = "31222c2eb2fd212308d8768322a38a407d2b81281f72fac9ef9be5bd72d48bbe"
GEN = "2d2e591cfda9054bad68acc2f6ed514d159fc6ca863db12e0b8741e18dc80516"
ASSEMBLY = "eonmedimage.retained-native-ring-jacobian"
ROOT = "eonmedimage.finite-window-ring-closure"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "not a regular evidence file")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def pairs(items):
    d = dict(items)
    check(len(d) == len(items), "duplicate JSON key")
    return d


def bad(value):
    raise ValueError("nonfinite JSON constant: " + value)


def read(path):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16*1024**2,
          "invalid evidence JSON")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=bad)


def inventory(root):
    check(root.is_dir() and not root.is_symlink(), "invalid evidence directory")
    out = {}
    for p in sorted(root.rglob("*")):
        check(not p.is_symlink(), "symlink in evidence")
        if not p.is_dir():
            out[p.relative_to(root).as_posix()] = digest(p)
    return out


def package(root, schema, expected):
    files = inventory(root)
    check(files.pop("manifest.json", None) == expected, "manifest digest mismatch")
    check(read(root/"manifest.json") == {"schema": schema, "version": 1, "files": files},
          "manifest inventory mismatch")
    r = read(root/"report.json")
    check(r["schema"] == schema and r["version"] == 1, "wrong receipt schema")
    return r


def vector(v, n):
    a = np.asarray(v)
    check(a.shape == (n,) and a.dtype.kind in "iuf" and np.isfinite(a).all(), "invalid numeric vector")
    return a.astype(float)


def equal(a, b, n):
    check(np.array_equal(vector(a, n), vector(b, n)), "inconsistent receipt vector")


def anchor(r):
    check((r["source_outer_sha256"], r["source_generation_sha256"], r["start_s"], r["duration_s"])
          == (OUTER, GEN, H, H), "wrong source anchor")


def evaluate(records, p, root=None):
    check(set(records) == set(PORTS), "incomplete domains")
    q, u, scale = np.zeros(3), np.zeros(3), np.zeros(3)
    ids, rejected = {}, []
    for d, ix in PORTS.items():
        r = records[d]
        anchor(r)
        check(r["domain"] == d and r["time_level"] == "finite_window_mean"
              and r["flow_orientation"] == "inward_positive", "wrong domain convention")
        equal(r["held_pressure_pa"], p[ix], 2)
        ids[d] = r["evidence_sha256"]
        check(isinstance(ids[d], str) and re.fullmatch(r"[0-9a-f]{64}", ids[d]), "bad evidence hash")
        accepted = r["state"] == "ACCEPTED"
        check(accepted or r["state"] == "NATIVE_TRIAL_REJECTED", "invalid candidate state")
        if root is not None:
            sub = root/d
            f = inventory(sub)
            check(f.pop("manifest.json", None) == ids[d]
                  and read(sub/"manifest.json") == {"domain": d, "files": f}, "candidate manifest mismatch")
            if d == "3D":
                raw = (sub/"trial/trials.jsonl").read_text(encoding="utf-8").splitlines()
                check(len(raw) == 1, "wrong 3D candidate count")
                native = json.loads(raw[0], object_pairs_hook=pairs, parse_constant=bad)
                check(native["arm"] == "candidate", "wrong 3D arm")
            else:
                native = read(sub/"trial/receipt.json")
                check(native["source_unchanged"] is True, "native source changed")
            check(native["state"] == r["state"], "native state mismatch")
            if accepted or d == "3D":
                check(native["start_s"] == H and native["duration_s"] == H, "native window mismatch")
                equal(native["pressure_pa"], p[ix], 2)
            if accepted and d != "3D":
                check(native["end_s"] == 2*H, "wrong native endpoint clock")
            if accepted:
                audit = read(sub/"independent-audit.json")
                for name in ("mean_inward_flow_m3_s", "comparison_budget_m3_s"):
                    equal(audit[name], r[name], 2)
                if d == "0D":
                    raw_q = vector(native["native_inward_m3"], 2)/H
                elif d == "1D":
                    check([v["node"] for v in native["native_ports"]] == [1, 2], "1D port order")
                    raw_q = -vector([v["outward_m3"] for v in native["native_ports"]], 2)/H
                else:
                    check([v["tag"] for v in native["ports"]] == [1, 2], "3D port order")
                    raw_q = -vector([v["outward_flow_m3_s"] for v in native["ports"]], 2)
                audited_q = vector(r["mean_inward_flow_m3_s"], 2)
                tol = (1e-14 if d == "3D" else 1e-18/H) + 1e-9*np.maximum(abs(raw_q), abs(audited_q))
                check(np.all(abs(raw_q-audited_q) <= tol), "raw native flux mismatch")
            else:
                check("independent-audit.json" not in f, "rejected candidate has audit")
        if not accepted:
            check(not ({"mean_inward_flow_m3_s", "comparison_budget_m3_s"} & set(r)), "rejected flux leaked")
            rejected.append(d)
            continue
        flow, budget = vector(r["mean_inward_flow_m3_s"], 2), vector(r["comparison_budget_m3_s"], 2)
        check(np.all(budget >= 0), "negative comparison scale")
        q[ix] += flow
        u[ix] += budget
        scale[ix] = np.maximum(scale[ix], abs(flow))
    row = {"accepted": not rejected, "pressure_pa": p.tolist(), "evidence": ids}
    if rejected:
        return {**row, "rejected_domains": rejected}
    bound = np.minimum(1e-12 + 1e-9*scale, 5e-13/H)
    check(np.isfinite(q).all() and np.isfinite(u).all(), "nonfinite residual")
    return {**row, "residual_m3_s": q.tolist(), "comparison_scale_m3_s": u.tolist(),
            "residual_budget_m3_s": bound.tolist(), "volume_residual_m3": (H*q).tolist(),
            "closed": bool(np.all(abs(q)+u <= bound))}


def review(assembly_dir, root_dir, assembly_sha, root_sha):
    a = package(assembly_dir, ASSEMBLY, assembly_sha)
    r = package(root_dir, ROOT, root_sha)
    anchor(r)
    anchor(a["assembly"])
    check(a["source_unchanged"] is True and a["native_runs_performed"] == 0
          and r["assembly_manifest_sha256"] == assembly_sha and r["source_unchanged"] is True
          and r["method"] == "screened-modified-newton" and r["radius_pa"] == .25
          and r["native_checkpoint_committed"] is False
          and r["native_coupled_restart_qualified"] is False
          and r["instantaneous_jacobian_qualified"] is False, "wrong method or qualification scope")
    p0 = vector(a["assembly"]["held_pressure_pa"], 3)
    equal(p0, r["held_pressure_pa"], 3)
    history = r["history"]
    dirs = sorted(root_dir.glob("candidate-*"))
    n = r["native_candidate_evaluations"]
    check(type(n) is int and 1 <= n <= 72 and len(dirs) == n == len(history)-1
          and [x.name for x in dirs] == [f"candidate-{i:04d}" for i in range(1, n+1)],
          "incomplete native history")
    baseline = evaluate(a["baseline"], p0)
    check(baseline["accepted"] and not baseline["closed"]
          and history[0] == {"iteration": 0, "alpha": 0., **baseline}, "wrong baseline history")
    seen = {tuple(p0)}
    closed = []
    for sub, h in zip(dirs, history[1:]):
        p = vector(h["pressure_pa"], 3)
        check(tuple(p) not in seen and np.max(abs(p-p0)) <= .25, "duplicate or out-of-radius command")
        seen.add(tuple(p))
        check(type(h["iteration"]) is int and 1 <= h["iteration"] <= 8
              and h["alpha"] in [2.**(-k) for k in range(9)], "invalid iteration controls")
        actual = evaluate(read(sub/"records.json"), p, sub)
        check(h == {"iteration": h["iteration"], "alpha": h["alpha"], **actual}, "history differs from raw receipts")
        if actual.get("closed"):
            closed.append(actual)
    check(r["state"] == "CLOSED" and len(closed) == 1 and history[-1]["closed"] is True,
          "no unique newly evaluated final root")
    root = closed[0]
    equal(r["candidate_pressure_pa"], root["pressure_pa"], 3)
    check(r["candidate_evidence"] == root["evidence"], "unbound final candidate")
    return {"schema": "eonmedimage.independent-root-receipt-review", "version": 1,
            "assembly_manifest_sha256": assembly_sha, "root_manifest_sha256": root_sha,
            "native_candidate_receipts_reviewed": n, "native_runs_performed": 0,
            "candidate_pressure_pa": root["pressure_pa"], "residual_m3_s": root["residual_m3_s"],
            "comparison_scale_m3_s": root["comparison_scale_m3_s"],
            "residual_budget_m3_s": root["residual_budget_m3_s"],
            "receipt_closure_confirmed": True, "raw_state_reconstruction_performed": False,
            "native_restart_qualified": False, "periodic_qualified": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--assembly-manifest", required=True)
    p.add_argument("--root-manifest", required=True)
    a = p.parse_args()
    print(json.dumps(review(a.assembly, a.root, a.assembly_manifest, a.root_manifest), indent=2, allow_nan=False))
