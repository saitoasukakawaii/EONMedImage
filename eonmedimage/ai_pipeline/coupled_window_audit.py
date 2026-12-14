"""Bind reviewed multiscale port maps to accepted-window conservation ledgers.

Closed, nonoverlapping held-pressure domains only. No coupled solver
execution, endpoint-flow quadrature, or clinical/physiological approval.
"""
import argparse
import json
import math
from pathlib import Path
import re

from ..exchange.bundle import digest
from ..exchange.coupling_ledger import audit_ledger
from .coupling_exchange import _validate,UPSTREAM
from .multiscale_handoff import check_multiscale
from .native_pair import archive_pair,verify_archive

SCHEMA="eonmedimage.ai.coupled-window-audit.v1"
LIMITS={"abs_volume_m3","abs_pressure_pa","abs_work_j","relative",
        "storage_abs_m3","storage_relative"}


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file(): raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _pin(path,sha):
    p=Path(path)
    if (not isinstance(sha,str) or not re.fullmatch(r"[0-9a-f]{64}",sha)
            or p.is_symlink() or digest(p)!=sha):
        raise ValueError("pinned coupling asset differs")


def _number(v):
    return type(v) in (int,float) and math.isfinite(v)


def _policy(d):
    if (not isinstance(d,dict) or set(d)!={"schema","evidence","evidence_sha256","multiscale",
            "multiscale_sha256","exchange","exchange_sha256","ledger","ledger_sha256",
            "pressure_reference","pressure_policy","closed_nonoverlapping_domains",
            "ledger_convention","start_s","dt_s","windows","clock_atol_s","max_ledger_bytes",
            "min_domain_exchange_m3","gates"} or d["schema"]!=SCHEMA
            or d["pressure_policy"]!="held_per_window" or d["closed_nonoverlapping_domains"] is not True
            or not isinstance(d["pressure_reference"],str) or not d["pressure_reference"].strip()
            or d["ledger_convention"] not in ("native_signed","positive_into_domain")
            or any(not _number(d[k]) for k in ("start_s","dt_s","clock_atol_s","min_domain_exchange_m3"))
            or d["start_s"]<0 or d["dt_s"]<=0 or not 0<d["clock_atol_s"]<d["dt_s"]*.01
            or d["clock_atol_s"]>1e-6 or d["min_domain_exchange_m3"]<=0
            or type(d["windows"]) is not int or not 1<=d["windows"]<=100000
            or type(d["max_ledger_bytes"]) is not int or not 1<=d["max_ledger_bytes"]<=2**30
            or any(not isinstance(d[k],str) or not Path(d[k]).is_absolute()
                   for k in ("evidence","multiscale","exchange","ledger"))):
        raise ValueError("explicit bounded held-pressure coupling audit policy required")
    g=d["gates"]
    if (not isinstance(g,dict) or set(g)!=LIMITS
            or any(not _number(v) or v<0 for v in g.values()) or g["storage_abs_m3"]<=0):
        raise ValueError("explicit conservation/work/inventory tolerances required")


def _exchange(e,d):
    if (e.get("schema")!="eonmedimage.ai.coupling-exchange.v1" or e.get("upstream_revision")!=UPSTREAM
            or e.get("state")!="PORT_MAP_ONLY_NOT_COUPLED"
            or e.get("volume_convention")!="positive_into_domain"
            or e.get("units")!={"pressure":"Pa","integrated_volume":"m3","time":"s"}
            or e.get("pressure_reference")!=d["pressure_reference"]):
        raise ValueError("reviewed exchange units or common pressure reference differ")
    if {v["dimension"] for v in e["domains"].values()}!={"0D","1D","3D"}:
        raise ValueError("explicit 0D, 1D and 3D domain coverage required")
    return _validate(e["domains"],e["junctions"],e["3d_tags"])


def normalize(rows,exchange,policy):
    """Translate exactly one declared sign convention to the existing audit ABI."""
    ports=_exchange(exchange,policy)
    if len(rows)!=policy["windows"]: raise ValueError("incomplete accepted window count")
    convention=policy["ledger_convention"]
    vk,wk=("native_volume_m3","native_work_j") if convention=="native_signed" else ("inward_volume_m3","inward_work_j")
    records=[]; max_exchange={k:0. for k in exchange["domains"]}
    for i,row in enumerate(rows):
        if (not isinstance(row,dict) or set(row)!={"t0","t1","domains"}
                or not all(_number(row[k]) for k in ("t0","t1"))
                or not math.isclose(row["t0"],policy["start_s"]+i*policy["dt_s"],rel_tol=0,abs_tol=policy["clock_atol_s"])
                or not math.isclose(row["t1"],policy["start_s"]+(i+1)*policy["dt_s"],rel_tol=0,abs_tol=policy["clock_atol_s"])
                or set(row["domains"])!=set(exchange["domains"])):
            raise ValueError("accepted window grid/domain coverage differs")
        domains={}
        for name,record in row["domains"].items():
            if (not isinstance(record,dict) or set(record)!={"volume_before_m3","volume_after_m3","ports"}
                    or any(not _number(record[k]) or record[k]<=0 for k in ("volume_before_m3","volume_after_m3"))
                    or not isinstance(record["ports"],list)):
                raise ValueError("explicit positive domain inventory required")
            seen=set(); converted=[]
            for p in record["ports"]:
                if (not isinstance(p,dict) or set(p)!={"id","pressure_pa",vk,wk}
                        or type(p["id"]) is not int or p["id"] in seen or (name,p["id"]) not in ports
                        or any(not _number(p[k]) for k in ("pressure_pa",vk,wk))):
                    raise ValueError("missing, duplicate or invalid native port exchange")
                seen.add(p["id"])
                sign=ports[name,p["id"]]["native_volume_sign"] if convention=="native_signed" else 1
                v=sign*p[vk]; w=sign*p[wk]
                max_exchange[name]=max(max_exchange[name],abs(v))
                converted.append({"id":p["id"],"pressure_pa":p["pressure_pa"],
                                  "inward_volume_m3":v,"inward_work_j":w})
            if seen!={p["index"] for p in exchange["domains"][name]["ports"]}:
                raise ValueError("missing accepted native port record")
            domains[name]={"volume_before_m3":record["volume_before_m3"],
                           "volume_after_m3":record["volume_after_m3"],
                           "ports":sorted(converted,key=lambda x:x["id"])}
        records.append({"t0":row["t0"],"t1":row["t1"],"domains":domains})
    return records,max_exchange


def evaluate(rows,exchange,policy):
    records,activity=normalize(rows,exchange,policy)
    domain_ports={k:[p["index"] for p in v["ports"]] for k,v in exchange["domains"].items()}
    junctions=[j["ports"] for j in exchange["junctions"]]
    base=audit_ledger(records,domain_ports=domain_ports,junctions=junctions,**policy["gates"])
    # Per-junction cumulative signed volume and pressure work are
    # descriptive additional quantities, never a substitute for the
    # per-window balance gate (opposite residuals can cancel).
    totals={j["name"]:{"volume":[],"work":[]} for j in exchange["junctions"]}
    for row in records:
        data={(name,p["id"]):p for name,v in row["domains"].items() for p in v["ports"]}
        for j in exchange["junctions"]:
            values=[data[tuple(k)] for k in j["ports"]]
            totals[j["name"]]["volume"].append(math.fsum(p["inward_volume_m3"] for p in values))
            totals[j["name"]]["work"].append(math.fsum(p["inward_work_j"] for p in values))
    cumulative={name:{"signed_volume_residual_m3":math.fsum(v["volume"]),
                      "signed_pressure_work_residual_j":math.fsum(v["work"]),
                      "max_abs_window_volume_residual_m3":max(map(abs,v["volume"])),
                      "max_abs_window_pressure_work_residual_j":max(map(abs,v["work"]))}
                for name,v in totals.items()}
    inactive=sorted(k for k,v in activity.items() if v<policy["min_domain_exchange_m3"])
    return {"ledger_audit":base,"junction_cumulative":cumulative,"max_domain_exchange_m3":activity,
            "insufficient_exchange_domains":inactive,"passed":base["passed"] and not inactive,
            "scope":"closed held-pressure accepted-window volume/pressure/work checks; not total mechanical energy or physiological validation"}


def audit(spec):
    sha=digest(spec); d=_read(spec); _policy(d)
    _pin(Path(d["evidence"])/"manifest.json",d["evidence_sha256"])
    _pin(Path(d["multiscale"])/"manifest.json",d["multiscale_sha256"])
    _pin(d["exchange"],d["exchange_sha256"]); _pin(d["ledger"],d["ledger_sha256"])
    reviewed=check_multiscale(d["evidence"],d["multiscale"])
    exchange=_read(d["exchange"]); _exchange(exchange,d)
    if (reviewed["source_manifest_sha256"]!=d["evidence_sha256"]
            or exchange["source_manifest_sha256"]!=d["evidence_sha256"]
            or exchange["multiscale_sha256"]!=d["multiscale_sha256"]
            or set(exchange["3d_tags"])!={1,*reviewed["outlet_tags"]}):
        raise ValueError("exchange not bound to the reviewed common geometry")
    path=Path(d["ledger"])
    if path.stat().st_size>d["max_ledger_bytes"]: raise ValueError("ledger exceeds byte budget")
    rows=[]
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip(): raise ValueError("empty ledger row")
            rows.append(json.loads(line))
            if len(rows)>d["windows"]: raise ValueError("extra accepted windows")
    result=evaluate(rows,exchange,d)
    if digest(spec)!=sha: raise ValueError("audit policy changed")
    _pin(Path(d["evidence"])/"manifest.json",d["evidence_sha256"])
    _pin(Path(d["multiscale"])/"manifest.json",d["multiscale_sha256"])
    _pin(d["exchange"],d["exchange_sha256"]); _pin(d["ledger"],d["ledger_sha256"])
    return {"schema":SCHEMA+".result","spec_sha256":sha,"reviewed_evidence_sha256":d["evidence_sha256"],
            "multiscale_sha256":d["multiscale_sha256"],"exchange_sha256":d["exchange_sha256"],
            "ledger_sha256":d["ledger_sha256"],"implementation_sha256":digest(Path(__file__)),
            "result":result,
            "scope":"operator-supplied accepted native ledger bound to local reviewed exchange; producer provenance is not authenticated; no new coupled solve"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("archive"); p.add_argument("--verify-sha256")
    a=p.parse_args(argv); r=audit(a.spec)
    sha=verify_archive(a.archive,a.verify_sha256,r) if a.verify_sha256 is not None else archive_pair(a.archive,r)
    print(json.dumps({"archive_sha256":sha,**r},allow_nan=False))
    return 0 if r["result"]["passed"] else 2


if __name__=="__main__": raise SystemExit(main())
