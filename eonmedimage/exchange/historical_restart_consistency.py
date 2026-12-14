"""Read-only accepted-history and detached endpoint consistency audit.

The historical ledger is never edited. A conservative endpoint change is
not a reconstruction of historical substeps or a coupled DAE restart.
"""
import math

from .coupling_ledger import audit_ledger
from .joint_restart import audit_inventory

DOMAINS = ("0D", "1D", "3D")
RING = (
    ("0D_to_1D", ("0D", 0), ("1D", 0)),
    ("1D_to_3D", ("1D", 1), ("3D", 0)),
    ("3D_to_0D", ("3D", 1), ("0D", 1)),
)


def _source_bound(domain, source):
    # The existing low-dimensional and independent 3D ledger binding
    # tolerances are not candidate conservation tolerances.
    return {"0D": 1e-14, "1D": 1e-16+1e-10*source, "3D": 1e-12}[domain]


def audit_frozen_history(records, junctions, time_s, accepted, candidates):
    """Replay the original ledger and diagnose detached terminal changes.

    A candidate may retain the original ledger only as historical evidence.
    Counterfactual residuals replace a single terminal inventory in the
    arithmetic, not a window, flux, pressure, work or checkpoint record.
    """
    if (not isinstance(records, list) or not records
            or not math.isfinite(time_s) or time_s <= 0
            or not isinstance(candidates, dict) or not candidates
            or any(not isinstance(k, str) or not k for k in candidates)):
        raise ValueError("complete accepted history and named candidates required")
    want = {frozenset((a,b)) for _,a,b in RING}
    try:
        got = [frozenset(tuple(p) for p in j) for j in junctions]
    except (TypeError, ValueError) as exc:
        raise ValueError("wrong reviewed history ring") from exc
    if len(got)!=3 or set(got)!=want or any(len(j)!=2 for j in junctions):
        raise ValueError("wrong reviewed history ring")
    # Reuse the original acceptance thresholds, not a looser candidate gate.
    ledger = audit_ledger(records,domain_ports={d:[0,1] for d in DOMAINS},
                          junctions=junctions,abs_volume_m3=5e-13,
                          abs_pressure_pa=1e-8,abs_work_j=1e-12,
                          storage_abs_m3=1e-11,storage_relative=.03)
    if not ledger["passed"]:
        raise ValueError("original accepted ledger failed its existing gate")
    previous=0.
    for row in records:
        if row["t0"]!=previous or row["t1"]<=previous:
            raise ValueError("accepted history time is not exactly contiguous")
        previous=row["t1"]
    if previous!=time_s:
        raise ValueError("accepted history endpoint mismatch")
    audit_inventory(accepted,accepted)
    history={}
    for domain in DOMAINS:
        windows=[r["domains"][domain] for r in records]
        port_values={i:[] for i in (0,1)}
        port_works={i:[] for i in (0,1)}
        gaps=[]
        residuals=[]
        for i,row in enumerate(windows):
            ports={p["id"]:p for p in row["ports"]}
            if any(type(p["id"]) is not int for p in row["ports"]):
                raise ValueError("invalid historical port identity")
            inward=[float(ports[j]["inward_volume_m3"]) for j in (0,1)]
            for j in (0,1):
                port_values[j].append(inward[j])
                port_works[j].append(float(ports[j]["inward_work_j"]))
            start,end=float(row["volume_before_m3"]),float(row["volume_after_m3"])
            residuals.append(math.fsum([end,-start,*(-v for v in inward)]))
            if i:
                gaps.append(start-float(windows[i-1]["volume_after_m3"]))
        start=float(windows[0]["volume_before_m3"])
        last=windows[-1]
        end=float(last["volume_after_m3"])
        source=float(accepted[domain])
        bound=_source_bound(domain,source)
        if abs(source-end)>bound:
            raise ValueError("accepted physical inventory differs from history: "+domain)
        inward=[v for j in (0,1) for v in port_values[j]]
        terminal=[float(p["inward_volume_m3"]) for p in last["ports"]]
        def balance(volume):
            return math.fsum([volume,-start,*(-v for v in inward)])
        native_residual=balance(end)
        source_residual=balance(source)
        history[domain]={
            "initial_inventory_m3":start,"recorded_terminal_inventory_m3":end,
            "reconstructed_source_inventory_m3":source,
            "source_binding_error_m3":source-end,"source_binding_budget_m3":bound,
            "port_inward_volume_m3":[math.fsum(port_values[j]) for j in (0,1)],
            "port_inward_pressure_work_j":[math.fsum(port_works[j]) for j in (0,1)],
            "native_cumulative_residual_m3":native_residual,
            "source_cumulative_residual_m3":source_residual,
            "sum_window_residuals_m3":math.fsum(residuals),
            "sum_interwindow_inventory_gaps_m3":math.fsum(gaps),
            "decomposition_roundoff_m3":math.fsum([native_residual,-math.fsum(residuals),-math.fsum(gaps)]),
            "native_last_window_residual_m3":residuals[-1],
            "last_window_start_m3":float(last["volume_before_m3"]),
            "last_window_inward_volume_m3":math.fsum(terminal),
            "last_window_storage_budget_m3":1e-11+.03*math.fsum(abs(v) for v in terminal),
        }
    ports={(d,i):history[d]["port_inward_volume_m3"][i]
           for d in DOMAINS for i in (0,1)}
    works={(d,i):history[d]["port_inward_pressure_work_j"][i]
           for d in DOMAINS for i in (0,1)}
    junction_totals={name:{"integrated_inward_sum_m3":math.fsum([ports[a],ports[b]]),
                           "integrated_pressure_work_sum_j":math.fsum([works[a],works[b]])}
                     for name,a,b in RING}
    results={}
    for key,candidate in candidates.items():
        inv=audit_inventory(accepted,candidate)
        rows={}
        for domain in DOMAINS:
            h=history[domain]
            change=inv["domains"][domain]["defect_m3"]
            # Use the perturbation increment, avoiding cancellation between
            # a new large inventory and the original historical flux sum.
            cumulative=math.fsum([h["source_cumulative_residual_m3"],change])
            terminal=math.fsum([h["native_last_window_residual_m3"],
                                 h["source_binding_error_m3"],change])
            rows[domain]={
                "candidate_inventory_m3":float(candidate[domain]),
                "change_from_source_m3":change,
                "counterfactual_cumulative_residual_m3":cumulative,
                "counterfactual_last_window_residual_m3":terminal,
                "counterfactual_last_window_within_original_storage_budget":
                    abs(terminal)<=h["last_window_storage_budget_m3"],
            }
        results[key]={"separate_inventory":inv,"domains":rows,
                      "candidate_history_reconstructed":False,
                      "native_coupled_restart_qualified":False}
    return {"time_s":time_s,"accepted_ledger":ledger,"historical_domains":history,
            "historical_junctions":junction_totals,"cases":results,
            "history_rewritten":False,"candidate_history_reconstructed":False,
            "native_coupled_restart_qualified":False,
            "scope":"historical endpoint diagnostics only; no candidate time integration"}
