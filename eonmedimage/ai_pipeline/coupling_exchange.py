"""Neutral, explicitly reviewed EONCardioCoupling port map and volume audit.

Reference contract: EONCardioCoupling c9e59da3f328f98fc75c0aaa663d2214a767e53a.
The package is not a native solver input format and does not run a coupling
iteration. Domains must represent nonoverlapping physical regions.
"""
import json
from pathlib import Path
import math
from ..exchange.bundle import digest,dump_json
from .multiscale_handoff import check_multiscale

UPSTREAM="c9e59da3f328f98fc75c0aaa663d2214a767e53a"

def _validate(domains,junctions,tags):
    if not isinstance(domains,dict) or len(domains)<2 or not isinstance(junctions,list) or not junctions:
        raise ValueError("explicit domains and junctions required")
    ports={}; three=[]
    for domain,row in domains.items():
        if not isinstance(domain,str) or not domain or set(row)!={"dimension","ports"} or row["dimension"] not in ("0D","1D","3D") or not isinstance(row["ports"],list) or not row["ports"]:
            raise ValueError("invalid domain port specification")
        indices=[]
        for p in row["ports"]:
            if set(p)!={"index","tag","native_volume_sign"} or type(p["index"])is not int or p["index"]<0 or type(p["tag"])is not int or p["tag"]<1 or type(p["native_volume_sign"])is not int or p["native_volume_sign"] not in (-1,1):
                raise ValueError("explicit port index, tag and native-to-inward sign required")
            key=(domain,p["index"])
            if key in ports: raise ValueError("duplicate port")
            ports[key]=p; indices.append(p["index"])
            if row["dimension"]=="3D": three.append(p["tag"])
        if sorted(indices)!=list(range(len(indices))): raise ValueError("port indices must be contiguous zero-based")
    if len(three)!=len(set(three)) or set(three)!=set(tags):
        raise ValueError("3D tags differ from reviewed geometry")
    used=set(); names=set()
    for j in junctions:
        if set(j)!={"name","ports"} or not isinstance(j["name"],str) or not j["name"] or j["name"] in names:
            raise ValueError("unique explicit junction name required")
        names.add(j["name"])
        if not isinstance(j["ports"],list) or len(j["ports"])<2:
            raise ValueError("junction requires multiple ports")
        keys=[]
        for p in j["ports"]:
            if not isinstance(p,list) or len(p)!=2 or not isinstance(p[0],str) or type(p[1])is not int:
                raise ValueError("junction reference is [domain,index]")
            key=tuple(p)
            if key not in ports or key in used: raise ValueError("missing or multiply assigned port")
            used.add(key); keys.append(key)
        if len({k[0] for k in keys})<2: raise ValueError("cross-domain junction required")
    if used!=set(ports): raise ValueError("every exposed port must belong to exactly one junction")
    return ports

def export_coupling(evidence,multiscale,destination,*,domains,junctions,reviewed,nonoverlapping,pressure_reference):
    if reviewed is not True or nonoverlapping is not True or not isinstance(pressure_reference,str) or not pressure_reference.strip():
        raise ValueError("reviewed nonoverlapping domains and common gauge reference required")
    r=check_multiscale(evidence,multiscale)
    tags=[1,*r["outlet_tags"]]; _validate(domains,junctions,tags)
    doc={"schema":"eonmedimage.ai.coupling-exchange.v1","upstream_revision":UPSTREAM,
         "source_manifest_sha256":r["source_manifest_sha256"],"multiscale_sha256":digest(Path(multiscale)/"manifest.json"),
         "units":{"pressure":"Pa","integrated_volume":"m3","time":"s"},"volume_convention":"positive_into_domain",
         "pressure_reference":pressure_reference,"domains":domains,"junctions":junctions,"3d_tags":tags,
         "state":"PORT_MAP_ONLY_NOT_COUPLED","scope":"neutral manifest; operator-reviewed domain decomposition, not native coupling execution"}
    out=Path(destination)
    if out.exists() or out.is_symlink(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f: json.dump(doc,f,indent=2,sort_keys=True,allow_nan=False)
    return doc

def audit_junction_volumes(exchange,volumes,*,macro_step_s,abs_flow_tol,rel_flow_tol):
    """Convert native integrated volume to inward convention and check each junction."""
    if exchange.get("schema")!="eonmedimage.ai.coupling-exchange.v1" or exchange.get("upstream_revision")!=UPSTREAM:
        raise ValueError("unsupported neutral exchange")
    ports=_validate(exchange["domains"],exchange["junctions"],exchange["3d_tags"])
    if not all(math.isfinite(x) for x in (macro_step_s,abs_flow_tol,rel_flow_tol)) or macro_step_s<=0 or abs_flow_tol<0 or rel_flow_tol<0:
        raise ValueError("invalid macro step or tolerances")
    expected=set(exchange["domains"])
    if not isinstance(volumes,dict) or set(volumes)!=expected: raise ValueError("one native volume vector per domain required")
    inward={}
    for domain,row in exchange["domains"].items():
        v=volumes[domain]
        if len(v)!=len(row["ports"]) or not all(math.isfinite(x) for x in v): raise ValueError("invalid finite port volumes")
        for p in row["ports"]: inward[domain,p["index"]]=v[p["index"]]*p["native_volume_sign"]
    result=[]
    for j in exchange["junctions"]:
        v=[inward[tuple(k)] for k in j["ports"]]
        residual=sum(v)/macro_step_s
        tol=abs_flow_tol+rel_flow_tol*sum(abs(x) for x in v)/macro_step_s
        result.append({"name":j["name"],"residual_m3_s":residual,"tolerance_m3_s":tol,"passed":abs(residual)<=tol})
    return {"passed":all(r["passed"] for r in result),"junctions":result,
            "scope":"signed integrated-volume consistency only; not converged pressure or native solver qualification"}
