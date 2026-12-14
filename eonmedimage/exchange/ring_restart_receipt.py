"""Strict detached outer-envelope and pinned native FSI descriptor readers."""
import math
import re

from .low_dimensional_state import Reader
from .finite_window_pressure_jacobian import array, positive, require

def quote(text):
    return '"'+text.replace("\\","\\\\").replace('"','\\"')+'"'


def outer(t,p,payload):
    t=positive(t,"outer clock")
    p=array(p,(3,),"outer pressure")
    require(len(payload)==3 and all(isinstance(x,str) and x for x in payload),"three native payloads required")
    lines=[f"EONCOUPLE 1 {t:.17g} 3 3"]
    for name,x,ports in zip(("0D_to_1D","1D_to_3D","3D_to_0D"),p,
                          ("0 0 1 0","1 1 2 0","2 1 0 1")):
        lines.append(f'{quote(name)} {x:.17g} 2 {ports}')
    return "\n".join([*lines,*(quote(x) for x in payload)])+"\n"


def fsi_descriptor(text):
    """Parse the exact pinned two-cap wire format; normalize path only."""
    r=Reader(text)
    for token in ("EONFSI","2","1","2","1","2"):r.expect(token)
    step=r.integer();t=r.scalar();dt=r.scalar();horizon=r.integer()
    count=r.integer()
    require(1<=count<=64 and step>=1 and horizon>=step and t>0 and dt>0,
            "invalid native FSI descriptor clock or identity")
    signature=[r.integer() for _ in range(count)]
    rel=r.take()
    require(re.fullmatch(r"trial-[0-9]+/checkpoint/generation_[0-9]+",rel) is not None,"unsafe FSI generation path")
    require(r.integer()==2,"wrong FSI exchange count")
    ports=[]
    for tag in (1,2):
        require(r.integer()==step and r.integer()==tag,"wrong FSI step/tag")
        start,end,h,p,a,q,v,w,v0,v1=[r.scalar() for _ in range(10)]
        require(end==t and start+h==t and start>=0 and h>0 and a>0 and v0>0 and v1>0
                and v==h*q and w==p*v,"wrong FSI exchange")
        ports.append({"start":start,"end":end,"duration":h,"pressure":p,"area":a,
                      "outward_flow":q,"outward_volume":v,"outward_work":w,
                      "before":v0,"after":v1})
    r.done()
    require(ports[0]["before"]==ports[1]["before"] and ports[0]["after"]==ports[1]["after"]
            and ports[0]["start"]==ports[1]["start"] and ports[0]["duration"]==ports[1]["duration"],
            "inconsistent FSI port inventories")
    return rel,{"step":step,"time":t,"dt":dt,"horizon":horizon,"signature":signature,"ports":ports}


