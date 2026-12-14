"""Independent 0D/1D coordinates for the pinned synthetic native ring.

The 0D law is deliberately limited to the reviewed linear/cosine
elastance and ideal-resistive valves. The 1D coordinates are FV cell
areas and flows, not cached reconstruction data. These are detached
candidates, NOT a native checkpoint writer or a general DAE projection.
"""
from dataclasses import dataclass
import math
import shlex

import numpy as np

PA_PER_MMHG=133.322387415
M3_PER_ML=1e-6
MAX_CELLS=2048
MAX_CHART_CELLS=512
MAX_TEXT=8*1024*1024
ZERO_FIELDS=("p","v","q","motion","ppc","qforward","qmean")
ONE_FIELDS=("area","flow","velocity","wave_speed","pressure","wss",
            "delta_area","delta_flow","left_area_hat","right_area_hat",
            "left_flow_hat","right_flow_hat","previous_area")
NODES=("upstream","downstream","ventricle","arterial","venous")
BRANCHES=(("proximal","arterial","upstream",False,"proximal_resistance_pa_s_m3"),
          ("distal","downstream","venous",False,"distal_resistance_pa_s_m3"),
          ("mitral","venous","ventricle",True,"mitral_resistance_pa_s_m3"),
          ("aortic","ventricle","arterial",True,"aortic_resistance_pa_s_m3"))
SCALES={"storage_m3":1e-10,"area_m2":1e-7,"flow_m3_s":1e-9}


def _tokens(text):
    if not isinstance(text,str) or not text or len(text)>MAX_TEXT:
        raise ValueError("bounded native checkpoint text required")
    try:return shlex.split(text,comments=False,posix=True)
    except ValueError as e:raise ValueError("invalid native quoted payload") from e


class Reader:
    def __init__(self,text):self.items=_tokens(text);self.pos=0
    def take(self):
        if self.pos>=len(self.items):raise ValueError("truncated native payload")
        v=self.items[self.pos];self.pos+=1;return v
    def expect(self,value):
        if self.take()!=value:raise ValueError("unexpected native identity or wire version")
    def integer(self):
        token=self.take()
        if not token or not token.lstrip("-").isdigit():raise ValueError("invalid native integer")
        try:return int(token)
        except ValueError as e:raise ValueError("invalid native integer") from e
    def scalar(self):
        v=float(self.take())
        if not math.isfinite(v):raise ValueError("nonfinite native scalar")
        return v
    def vector(self,expected=None):
        n=self.integer()
        if not 0<=n<=8*MAX_CELLS or expected is not None and n!=expected:
            raise ValueError("unexpected native vector size")
        return np.array([self.scalar() for _ in range(n)],float)
    def done(self):
        if self.pos!=len(self.items):raise ValueError("trailing native payload")


def _close(a,b,atol,rtol=0.):
    if not np.allclose(a,b,rtol=rtol,atol=atol):raise ValueError("native state or physical identity mismatch")


def outer_payload(text):
    r=Reader(text);r.expect("EONCOUPLE");r.expect("1");time=r.scalar()
    if r.integer()!=3 or r.integer()!=3 or time<=0:raise ValueError("wrong outer coupling clock or shape")
    p=[]
    for name,ports in (("0D_to_1D",(0,0,1,0)),("1D_to_3D",(1,1,2,0)),("3D_to_0D",(2,1,0,1))):
        r.expect(name);p.append(r.scalar())
        if r.integer()!=2 or tuple(r.integer() for _ in range(4))!=ports:
            raise ValueError("wrong outer coupling topology")
    payload=[r.take() for _ in range(3)];r.done()
    return time,np.array(p),payload


def verify_zero_identity(text,fixture):
    """Decode the exact adapter configuration identity, including omissions."""
    r=Reader(text)
    r.expect("EONCardio0D:01d285332ca03dda19558f3aeb7b230e3ce13f57:1")
    r.take()  # title has no physical meaning
    hr,tol,max_h=[r.scalar() for _ in range(3)]
    _close([hr,max_h],[60/fixture["period_s"],fixture["max_0d_substep_s"]],1e-14,1e-13)
    if tol<=0 or min(r.integer() for _ in range(4))<1:raise ValueError("invalid 0D solver controls")
    if tuple(r.integer() for _ in range(3))!=(0,0,0):raise ValueError("only reviewed backward Euler controls supported")
    if r.integer()!=2 or (r.integer(),r.integer())!=(0,1) or r.integer()!=5:
        raise ValueError("wrong 0D port/node identity")
    for i,name in enumerate(NODES):
        r.expect(name)
        if r.integer()!=[5,5,4,0,0][i]:raise ValueError("unsupported storage/activation type")
        actual=np.array([r.scalar() for _ in range(20)])
        expected=np.zeros(20)
        if i<2:
            expected[4]=fixture[("arterial","venous")[i]]["initial_pressure_pa"]/PA_PER_MMHG
        else:
            f=fixture[("pump","arterial","venous")[i-2]]
            C=f["compliance_m3_pa"];V=f["reference_volume_m3"];p=f["initial_pressure_pa"]
            expected[0]=1/(C*PA_PER_MMHG*1e6)
            expected[3]=V*1e6
            expected[2]=expected[3]+C*p*1e6
            if i==2:
                expected[1]=expected[0]*f["active_to_passive_elastance_ratio"]
                expected[7:10]=[f["onset_s"],f["rise_s"],f["fall_s"]]
        _close(actual,expected,1e-14,2e-13)
    if r.integer()!=4:raise ValueError("wrong 0D branch count")
    for name,src,dst,valve,key in BRANCHES:
        for v in (name,src,dst):r.expect(v)
        if r.integer()!=int(valve):raise ValueError("wrong ideal valve flag")
        actual=np.array([r.scalar() for _ in range(12)])
        expected=np.zeros(12);expected[0]=fixture[key]*1e-6/PA_PER_MMHG
        _close(actual,expected,1e-14,2e-13)
        if r.integer()!=0 or r.integer()!=0:raise ValueError("unsupported dynamic valve or bed")
    if tuple(r.integer() for _ in range(3))!=(0,0,0):
        raise ValueError("unsupported diaphragm/heart/coronary state")
    r.done()


def zero_state(text,fixture,time,pressure):
    r=Reader(text);r.expect("CARDIO0D");r.expect("1")
    identity=r.take();verify_zero_identity(identity,fixture)
    t,external,initial=[r.scalar() for _ in range(3)]
    if t!=time or external!=0 or initial<=0:
        raise ValueError("0D clock or external inventory mismatch")
    ports=np.array([r.scalar(),r.scalar()])*PA_PER_MMHG
    _close(ports,np.asarray(pressure)[[0,2]],1e-10,1e-13)
    fields={k:r.vector(n) for k,n in zip(ZERO_FIELDS,(5,5,4,0,0,None,None))}
    r.done()
    if any(len(fields[k]) not in (0,4) for k in ("qforward","qmean")):
        raise ValueError("unexpected 0D quadrature history size")
    p=fields["p"]*PA_PER_MMHG;v=fields["v"]*M3_PER_ML;q=fields["q"]*M3_PER_ML
    if np.any(v[:2]!=0) or np.any(v[2:]<=0) or np.any(fields["qforward"]<0):
        raise ValueError("invalid 0D storage or valve history")
    want=zero_algebraic(fixture,time,v[2:],ports)
    _close(p,want["pressure_pa"],1e-6)
    _close(q,want["flow_m3_s"],1e-10)
    return {"time_s":t,"identity":identity,"external_m3":external*M3_PER_ML,
            "initial_volume_m3":initial*M3_PER_ML,"port_pressure_pa":ports,
            "pressure_pa":p,"volume_m3":v,"flow_m3_s":q,
            "history_sizes":{k:len(fields[k]) for k in ("qforward","qmean")},
            "raw_history":{k:fields[k] for k in ("qforward","qmean")}}


def zero_algebraic(fixture,time,volume,ports):
    """Reconstruct same-time algebraic pressure and ideal valve branch flows."""
    v=np.asarray(volume,float);p0=np.asarray(ports,float)
    if v.shape!=(3,) or p0.shape!=(2,) or not np.isfinite(v).all() or not np.isfinite(p0).all() or np.any(v<=0):
        raise ValueError("positive finite storage volumes and two port pressures required")
    f=fixture["pump"];T=fixture["period_s"]
    age=(time-f["onset_s"])%T
    rise,fall=f["rise_s"],f["fall_s"]
    a=.5*(1-math.cos(math.pi*age/rise)) if age<rise else .5*(1+math.cos(math.pi*(age-rise)/fall)) if age<rise+fall else 0.
    elastance=np.array([(1+f["active_to_passive_elastance_ratio"]*a)/f["compliance_m3_pa"],
        1/fixture["arterial"]["compliance_m3_pa"],1/fixture["venous"]["compliance_m3_pa"]])
    reference=np.array([fixture[k]["reference_volume_m3"] for k in ("pump","arterial","venous")])
    p=np.concatenate((p0,elastance*(v-reference)))
    q=[];valves={}
    for name,src,dst,valve,key in BRANCHES:
        dp=float(p[NODES.index(src)]-p[NODES.index(dst)])
        q.append((max(dp,0.) if valve else dp)/fixture[key])
        if valve:valves[name]={"open":dp>0,"pressure_margin_pa":dp}
    return {"pressure_pa":p,"flow_m3_s":np.array(q),"elastance_pa_m3":elastance,
            "valves":valves}



def zero_directional_audit(fixture, time, volume, ports, direction, epsilon):
    """Audit fixed-time, fixed-port storage derivatives, including valve kinks.

    direction is dV/ds in SI m3 per dimensionless s. Backward secants
    use (q(0)-q(-epsilon))/epsilon, not the negative directional
    derivative. No temporal, history or native restart derivative is implied.
    """
    v = np.asarray(volume, float)
    d = np.asarray(direction, float)
    if d.shape != (3,) or not np.isfinite(d).all() or not math.isfinite(epsilon) or not 0 < epsilon <= 1:
        raise ValueError("finite storage direction and bounded positive amplitude required")
    base = zero_algebraic(fixture, time, v, ports)
    plus = zero_algebraic(fixture, time, v + epsilon*d, ports)
    minus = zero_algebraic(fixture, time, v - epsilon*d, ports)
    e = base["elastance_pa_m3"]
    dp = np.r_[0., 0., e*d]
    if not np.isfinite(dp).all():
        raise ValueError("nonfinite pressure direction")
    # A conservative roundoff scale includes the cancellation in V-Vref.
    ref = np.array([fixture[k]["reference_volume_m3"] for k in ("pump", "arterial", "venous")])
    pscale = np.r_[np.abs(ports), np.abs(e)*(np.abs(v)+np.abs(ref)+epsilon*np.abs(d))]
    branches = {}
    for i, (name, src, dst, valve, key) in enumerate(BRANCHES):
        a, b = NODES.index(src), NODES.index(dst)
        resistance = float(fixture[key])
        if not math.isfinite(resistance) or resistance <= 0:
            raise ValueError("finite positive branch resistance required")
        margin = float(base["pressure_pa"][a]-base["pressure_pa"][b])
        slope = float(dp[a]-dp[b])
        if not valve or margin > 0:
            right = left = slope/resistance
        elif margin < 0:
            right = left = 0.
        else:
            right, left = max(slope, 0.)/resistance, min(slope, 0.)/resistance

        def increment(delta):
            # Stable difference of two hinge values without subtracting
            # large nearly equal positive pressure margins.
            if not valve:
                return delta
            return max(delta, -margin) if margin >= 0 else max(margin+delta, 0.)

        predicted = np.array([increment(epsilon*slope), -increment(-epsilon*slope)])/(resistance*epsilon)
        observed = np.array([plus["flow_m3_s"][i]-base["flow_m3_s"][i],
                             base["flow_m3_s"][i]-minus["flow_m3_s"][i]])/epsilon
        tolerance = 128*np.finfo(float).eps*((pscale[a]+pscale[b])/resistance/epsilon
                    + abs(slope)/resistance + np.max(np.abs(predicted)))
        error = np.abs(observed-predicted)
        if not np.isfinite(np.r_[predicted, observed, tolerance, right, left]).all() or np.any(error > tolerance):
            raise ValueError("directional secant inconsistent with fixed-time branch law: "+name)
        crossing = None
        if valve and slope != 0:
            root = -margin/slope
            if math.isfinite(root) and -epsilon <= root <= epsilon:
                crossing = float(root)
        branches[name] = {
            "ideal_valve": valve, "pressure_margin_pa": margin,
            "pressure_direction_pa": slope,
            "right_derivative_m3_s": float(right), "left_derivative_m3_s": float(left),
            "predicted_forward_backward_m3_s": predicted.tolist(),
            "observed_forward_backward_m3_s": observed.tolist(),
            "observed_centered_m3_s": float(np.mean(observed)),
            "maximum_secant_error_m3_s": float(np.max(error)),
            "roundoff_budget_m3_s": float(tolerance),
            "switch_location_dimensionless": crossing,
            "smooth_on_closed_probe_interval": bool(not valve or crossing is None),
            "at_nonsmooth_base": bool(valve and margin == 0 and slope != 0),
        }
    return {"epsilon": float(epsilon), "pressure_direction_pa": dp.tolist(),
            "branches": branches, "fixed_time_and_ports": True,
            "native_restart_qualified": False}


def _yaml_identity_matches(actual,expected):
    # YAML::Dump can retain a JSON exponent such as 1e-05, which YAML
    # 1.1 readers may classify as text. Compare using the exact expected
    # JSON scalar type, without accepting changed numeric values.
    if isinstance(expected,dict):
        return isinstance(actual,dict) and set(actual)==set(expected) and all(
            _yaml_identity_matches(actual[k],v) for k,v in expected.items())
    if isinstance(expected,list):
        return isinstance(actual,list) and len(actual)==len(expected) and all(
            _yaml_identity_matches(a,b) for a,b in zip(actual,expected))
    if type(expected) is bool:
        return actual is expected or (isinstance(actual,str) and actual==str(expected).lower())
    if type(expected) in (float,int):
        if type(actual) not in (int,float,str):return False
        try:
            if type(expected) is int:
                return (type(actual) is int or isinstance(actual,str) and actual.lstrip("-").isdigit()) and int(actual)==expected
            v=float(actual)
            return math.isfinite(v) and v==expected
        except (ValueError,OverflowError):return False
    return type(actual) is type(expected) and actual==expected


def one_state(text,config,time):
    import yaml
    r=Reader(text);r.expect("CARDIO1D");r.expect("1")
    cfl=r.scalar();max_steps=r.integer();n=r.integer()
    if cfl!=.5 or max_steps!=10000 or n!=2:raise ValueError("wrong pinned 1D adapter policy")
    work=np.array([r.scalar() for _ in range(n)])
    native=Reader(r.take());r.done()
    native.expect("EON1D");native.expect("1")
    identity=native.take()
    # Native YAML::Dump is semantic configuration text, not a JSON hash.
    if not _yaml_identity_matches(yaml.safe_load(identity),config):raise ValueError("1D native configuration identity mismatch")
    t,dt=native.scalar(),native.scalar();step=native.integer()
    volume,limit=native.scalar(),native.scalar()
    if (t!=time or not 0<dt<=t or step<1 or volume<=0 or limit<=0 or native.integer()!=1 or len(config["network"])!=1):
        raise ValueError("invalid accepted 1D clock/inventory")
    spec=config["network"][0];M=spec["M"]
    if type(M) is not int or not 2<=M<=MAX_CELLS or spec.get("viscoelastic") or spec.get("phi_visco"):
        raise ValueError("unsupported bounded nonviscoelastic single vessel")
    native.expect(spec["label"])
    fields={}
    for k in ONE_FIELDS:
        fields[k]=native.vector(M if k in ("area","flow") else 0 if k=="previous_area" else None)
    stars=np.array([native.scalar() for _ in range(6)]);bad=native.integer();native.done()
    A=fields["area"];Q=fields["flow"]
    if np.any(A<=0) or min(stars[0],stars[1],stars[4])<=0 or bad>=0:
        raise ValueError("invalid accepted 1D fields or terminal state")
    dx=float(spec["L"])/M
    if not math.isfinite(dx) or dx<=0:raise ValueError("invalid FV cell spacing")
    actual=math.fsum(float(a)*dx for a in A)
    if abs(actual-volume)>1e-16+1e-10*volume:raise ValueError("1D cached inventory differs from cell areas")
    return {"time_s":t,"dt_s":dt,"native_step":step,"max_dt_s":limit,
            "label":spec["label"],"dx_m":dx,"volume_m3":volume,"area_m2":A,"flow_m3_s":Q,
            "port_work_j":work,"terminal_stars":stars,"cache_sizes":{k:len(v) for k,v in fields.items() if k not in ("area","flow")},
            "raw_cache":{k:v for k,v in fields.items() if k not in ("area","flow")}}


@dataclass(frozen=True)
class LowChart:
    """Dimensionless coordinates; volumes and FV areas have weighted inventory."""
    cells:int
    dx_m:float
    keys:tuple
    scales:np.ndarray
    inventory_gradient:np.ndarray
    basis:np.ndarray

    @classmethod
    def build(cls,cells,dx):
        if type(cells) is not int or not 4<=cells<=MAX_CHART_CELLS or not math.isfinite(dx) or dx<=0:
            raise ValueError("at least four bounded uniform FV cells required")
        keys=tuple([("0d.storage",i) for i in range(3)]+
                   [("1d.area",i) for i in range(1,cells-1)]+
                   [("1d.flow",i) for i in range(1,cells-1)])
        scale=np.array([SCALES["storage_m3"]]*3+[SCALES["area_m2"]]*(cells-2)+[SCALES["flow_m3_s"]]*(cells-2))
        g=np.array([1.]*3+[dx]*(cells-2)+[0.]*(cells-2))*scale
        # Construct one independent joint inventory tangent. The fixed
        # first and last FV cell fields are not included in this chart.
        _,_,Vh=np.linalg.svd((g/np.linalg.norm(g))[None,:],full_matrices=True)
        Z=Vh[1:].T.copy()
        return cls(cells,dx,keys,scale,g,Z)

    def direction(self,kind):
        n=len(self.keys);z=np.zeros(n)
        if kind=="storage":z[:3]=[1.,-1.,0.]
        elif kind=="area":z[3:5]=[1.,-1.]
        elif kind=="flow":z[3+self.cells-2]=1.
        elif kind=="redistribution":
            # One storage compartment gains the same volume the first
            # interior FV cell loses; only the detached combined volume
            # is preserved, not either subsystem's historic port ledger.
            z[0]=1.;z[3]=-self.inventory_gradient[0]/self.inventory_gradient[3]
        else:raise ValueError("unknown low-dimensional probe")
        z/=np.linalg.norm(z)
        if abs(self.inventory_gradient@z)>1e-12*np.linalg.norm(self.inventory_gradient):
            raise ValueError("nonconservative chart direction")
        return z

    def pair(self,fixture,time,zero,one,direction,epsilon):
        z=np.asarray(direction,float)
        if (z.shape!=self.scales.shape or not np.isfinite(z).all()
            or not math.isclose(np.linalg.norm(z),1.,rel_tol=1e-12,abs_tol=1e-12)
            or not 0<epsilon<=1 or abs(self.inventory_gradient@z)>1e-12*np.linalg.norm(self.inventory_gradient)):
            raise ValueError("bounded unit inventory tangent required")
        V=np.array(zero["volume_m3"][2:]);A=np.array(one["area_m2"]);Q=np.array(one["flow_m3_s"])
        if A.shape!=(self.cells,) or Q.shape!=A.shape:raise ValueError("1D source chart mismatch")
        source_volume=math.fsum([*V,*(A*self.dx_m)])
        original=zero_algebraic(fixture,time,V,zero["port_pressure_pa"])
        fields={};report={}
        for sign,label in ((1.,"plus"),(-1.,"minus")):
            dx=sign*epsilon*self.scales*z
            v=V+dx[:3];a=A.copy();q=Q.copy()
            a[1:-1]+=dx[3:3+self.cells-2];q[1:-1]+=dx[3+self.cells-2:]
            if np.any(v<=0) or np.any(a<=0) or not np.isfinite(q).all():
                raise ValueError("nonpositive or nonfinite detached state")
            actual=math.fsum([*v,*(a*self.dx_m)])
            error=actual-source_volume
            if abs(error)>64*np.finfo(float).eps*source_volume:
                raise ValueError("detached combined inventory not preserved")
            if not np.array_equal(a[[0,-1]],A[[0,-1]]) or not np.array_equal(q[[0,-1]],Q[[0,-1]]):
                raise ValueError("terminal adjacent cell fields changed")
            derived=zero_algebraic(fixture,time,v,zero["port_pressure_pa"])
            fields[label]={"storage_m3":v,"area_m2":a,"flow_m3_s":q,
                           "zero_pressure_pa":derived["pressure_pa"],"zero_flow_m3_s":derived["flow_m3_s"]}
            report[label]={"combined_inventory_error_m3":error,
                "zero_inventory_change_m3":math.fsum((v-V).tolist()),
                "one_inventory_change_m3":math.fsum(((a-A)*self.dx_m).tolist()),
                "minimum_area_m2":float(a.min()),"minimum_storage_m3":float(v.min()),
                "terminal_adjacent_cells_unchanged":True,"valves":derived["valves"],
                "valve_active_set_changed":any(derived["valves"][k]["open"]!=original["valves"][k]["open"] for k in original["valves"])}
        return report,fields


BASIS_DIAGNOSTICS = ("basis_orthogonality_frobenius", "inventory_tangent_residual_m3")


def compare_chart_report(archived, fresh):
    """Exact replay except representation-dependent SVD basis diagnostics.

    The two excluded scalars are independently checked against the
    corresponding stored/recomputed basis by verify_basis_replay.
    Every other identity, physical value and active-set decision is exact.
    """
    def visit(a, b, path):
        if type(a) is not type(b):
            raise ValueError("chart report type mismatch: "+path)
        if isinstance(b, dict):
            if set(a) != set(b):
                raise ValueError("chart report keys mismatch: "+path)
            for k in b:
                if path in ("report.stages.source", "report.stages.continued") and k in BASIS_DIAGNOSTICS:
                    continue
                visit(a[k], b[k], path+"."+k)
        elif isinstance(b, list):
            if len(a) != len(b):
                raise ValueError("chart report length mismatch: "+path)
            for i, (x, y) in enumerate(zip(a, b)):
                visit(x, y, path+"["+str(i)+"]")
        elif a != b:
            raise ValueError("chart report value mismatch: "+path)
    visit(archived, fresh, "report")


def verify_basis_replay(archived, fresh, gradient, archived_stage, fresh_stage):
    """Compare the tangent subspace, not the choice of orthonormal basis."""
    a, b, g = (np.asarray(x, float) for x in (archived, fresh, gradient))
    if (g.ndim != 1 or len(g)<2 or a.shape != (len(g), len(g)-1)
            or b.shape != a.shape or not all(np.isfinite(x).all() for x in (a,b,g))):
        raise ValueError("invalid tangent basis operands")
    norm_g = float(np.linalg.norm(g))
    if not math.isfinite(norm_g) or norm_g <= 0:
        raise ValueError("invalid inventory gradient")
    # Different BLAS kernels or basis orientations can change these
    # near-zero diagnostic norms. Validate against independently
    # recomputed invariants and explicitly bounded roundoff instead.
    slack = 64*np.finfo(float).eps*math.sqrt(len(g))
    for z, stage in ((a, archived_stage), (b, fresh_stage)):
        orth = float(np.linalg.norm(z.T@z-np.eye(z.shape[1])))
        tangent = float(np.linalg.norm(g@z))
        for key, actual, limit, budget in (
                (BASIS_DIAGNOSTICS[0], orth, 1e-10, slack),
                (BASIS_DIAGNOSTICS[1], tangent, 1e-12*norm_g, slack*norm_g)):
            recorded = stage[key]
            if (type(recorded) not in (int,float) or not math.isfinite(recorded)
                    or not math.isfinite(actual) or not 0 <= recorded <= limit
                    or actual > limit or abs(recorded-actual) > budget):
                raise ValueError("basis diagnostic inconsistent: "+key)
    if np.linalg.norm(a-b@(b.T@a))>1e-10:
        raise ValueError("stored chart basis differs from independently derived subspace")
