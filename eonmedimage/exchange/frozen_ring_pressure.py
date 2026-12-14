"""Detached instantaneous pressure closure of the reviewed 0D-1D-3D ring.

3D cap flows and all storage/FV states remain frozen. The elastic port
invariant is anchored to a verified same-time native observation, not a
historical star. This is not a 3D traction solve or a restart writer.
"""
from dataclasses import dataclass
import math


NAMES = ("0D_to_1D", "1D_to_3D", "3D_to_0D")
# New instantaneous research gate; not the historical volume ledger tolerance.
FLOW_ATOL = 1e-13
FLOW_RTOL = 1e-10


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite frozen-ring operand")
    return value


def _positive(value):
    value = _finite(value)
    if value <= 0:
        raise ValueError("nonpositive elastic or resistance operand")
    return value


def _tuple(values, size):
    values = tuple(_finite(x) for x in values)
    if len(values) != size:
        raise ValueError("wrong frozen-ring operand count")
    return values


def _close(a, b, scale):
    return abs(a-b) <= 2e-12*max(abs(a),abs(b),abs(scale))


@dataclass(frozen=True)
class ElasticPort:
    area0: float
    beta: float
    rho: float
    offset: float
    invariant: float  # outward u + 4c

    def __post_init__(self):
        for key in ("area0", "beta", "rho", "invariant"):
            object.__setattr__(self,key,_positive(getattr(self,key)))
        object.__setattr__(self,"offset",_finite(self.offset))

    @classmethod
    def from_observation(cls, port):
        """Re-anchor from a previously verified spatial native port receipt."""
        w = port["wall_parameters"]
        A0,beta,rho = (_positive(w[k]) for k in
                       ("face_reference_area_m2","face_beta_pa","density_kg_m3"))
        offset = _finite(w["external_pressure_pa"])+_finite(w["diastolic_pressure_pa"])
        A,p,q = (_positive(port["area_m2"]),_finite(port["pressure_pa"]),
                 _finite(port["outward_flow_m3_s"]))
        c = math.sqrt(beta*math.sqrt(A/A0)/(2*rho))
        u = q/A
        if (abs(u)>=c or not _close(p,offset+beta*(math.sqrt(A/A0)-1),beta)
                or not _close(_finite(port["inward_flow_m3_s"]),-q,A*c)
                or not _close(_finite(port["port_mach"]),abs(u)/c,1.)):
            raise ValueError("inconsistent elastic anchor observation")
        model = cls(A0,beta,rho,offset,u+4*c)
        if not _close(model.inward(p),-q,A*c):
            raise ValueError("elastic anchor replay mismatch")
        return model

    def inward(self, pressure):
        r = 1+(_finite(pressure)-self.offset)/self.beta
        if not math.isfinite(r) or r<=0:
            raise ValueError("pressure outside positive elastic radius")
        A = self.area0*r*r
        c = math.sqrt(self.beta*r/(2*self.rho))
        u = self.invariant-4*c
        if abs(u)>=c:
            raise ValueError("pressure outside subcritical characteristic")
        return _finite(-A*u)

    def interior_bounds(self):
        # |I-4c|<c implies I/5<c<I/3. Stay inside both sonic limits.
        def pressure(c):
            return _finite(self.offset+self.beta*(2*self.rho*c*c/self.beta-1))
        lo = pressure(self.invariant/5*(1+1e-10))
        hi = pressure(self.invariant/3*(1-1e-10))
        if lo>=hi:
            raise ValueError("empty subcritical pressure interval")
        self.inward(lo)
        self.inward(hi)
        return lo,hi


@dataclass(frozen=True)
class FrozenRing:
    inlet: ElasticPort
    outlet: ElasticPort
    arterial_pressure: float
    venous_pressure: float
    proximal_resistance: float
    distal_resistance: float
    cap_outward: tuple

    def __post_init__(self):
        if not isinstance(self.inlet,ElasticPort) or not isinstance(self.outlet,ElasticPort):
            raise ValueError("verified elastic port models required")
        for key in ("arterial_pressure","venous_pressure"):
            object.__setattr__(self,key,_finite(getattr(self,key)))
        for key in ("proximal_resistance","distal_resistance"):
            object.__setattr__(self,key,_positive(getattr(self,key)))
        object.__setattr__(self,"cap_outward",_tuple(self.cap_outward,2))

    def pair(self, index, pressure):
        p = _finite(pressure)
        if index==0:
            return (_finite((p-self.arterial_pressure)/self.proximal_resistance),self.inlet.inward(p))
        if index==1:
            return (self.outlet.inward(p),-self.cap_outward[0])
        if index==2:
            return (-self.cap_outward[1],_finite((p-self.venous_pressure)/self.distal_resistance))
        raise ValueError("invalid ring junction index")

    def junction(self,index,pressure):
        a,b = self.pair(index,pressure)
        return {"pressure_pa":_finite(pressure),"inward_flows_m3_s":[a,b],
                "residual_m3_s":math.fsum((a,b)),
                "budget_m3_s":FLOW_ATOL+FLOW_RTOL*max(abs(a),abs(b))}

    def evaluate(self,pressures):
        p = _tuple(pressures,3)
        return {name:self.junction(i,p[i]) for i,name in enumerate(NAMES)}

    def solve(self,held_pressures,max_pressure_change_pa):
        """Bounded monotone scalar solves; no partial solution is published."""
        held = _tuple(held_pressures,3)
        radius = _positive(max_pressure_change_pa)
        source = self.evaluate(held)
        attempts,roots = {},[]
        for i,name in enumerate(NAMES):
            lo,hi = _finite(held[i]-radius),_finite(held[i]+radius)
            if i<2:
                a,b = (self.inlet if i==0 else self.outlet).interior_bounds()
                lo,hi = max(lo,a),min(hi,b)
            if lo>hi:
                attempts[name] = {"state":"NO_SUBCRITICAL_INTERVAL"}
                continue
            L,R = self.junction(i,lo),self.junction(i,hi)
            info = {"pressure_bracket_pa":[lo,hi],
                    "endpoint_residual_m3_s":[L["residual_m3_s"],R["residual_m3_s"]]}
            def passed(v):
                return abs(v["residual_m3_s"]) <= v["budget_m3_s"]
            current = source[name]
            if passed(current):
                roots.append(held[i]);attempts[name]={**info,"state":"CLOSED","iterations":0}
                continue
            if passed(L):
                root = lo
            elif passed(R):
                root = hi
            elif L["residual_m3_s"]>0 or R["residual_m3_s"]<0:
                attempts[name] = {**info,"state":"NO_BRACKETED_ROOT"}
                continue
            else:
                root = None
                for k in range(80):
                    mid = lo+(hi-lo)/2
                    if mid==lo or mid==hi:
                        break
                    M = self.junction(i,mid)
                    if passed(M):
                        root=mid
                        break
                    if M["residual_m3_s"]<0:
                        lo=mid
                    else:
                        hi=mid
                if root is None:
                    attempts[name] = {**info,"state":"ROOT_TOLERANCE_NOT_MET"}
                    continue
                info["iterations"] = k+1
            roots.append(root)
            attempts[name] = {**info,"state":"CLOSED"}
        result = {"held_pressure_pa":list(held),"held_junctions":source,
                  "attempts":attempts,"max_pressure_change_pa":radius,
                  "candidate_pressures_pa":None,"candidate_junctions":None,
                  "frozen_3d_flow_closure":False,"native_coupled_restart_qualified":False,
                  "history_modified":False,"native_checkpoint_modified":False}
        if len(roots)!=3:
            return result
        candidate = self.evaluate(roots)
        if any(abs(row["residual_m3_s"])>row["budget_m3_s"] for row in candidate.values()):
            raise ValueError("final independent junction residual gate failed")
        if any(abs(x-y)>radius+4*math.ulp(max(abs(x),abs(y),radius)) for x,y in zip(roots,held)):
            raise ValueError("final pressure trust region exceeded")
        return {**result,"candidate_pressures_pa":roots,"candidate_junctions":candidate,
                "frozen_3d_flow_closure":True}
