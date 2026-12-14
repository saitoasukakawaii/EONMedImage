"""Independent offline review of the pinned MEDIMG-136E-04K evidence.

Read only four original synthetic-fixture archives. No production exchange
module, native executable, or extracted/generated checkpoint is used.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shlex
from zipfile import ZipFile

import h5py
import numpy as np

ARCHIVES = {
    "prior": "444253c737940ae8040a0dcaa44a042bd98a071d460b55c1350411e134d04e8a",
    "0D": "434d6d1772beceb02928d445f81b7f49edb411b05c8f90a186d510316598b9b7",
    "1D": "236b0528b2345a405a7b529b2569599f75e930e815d229266ddc4de894500cdf",
    "3D": "e62f9a5e9ab5be491fd5ec379839f74452dcdbe5efca69945c1405061d04bd93",
}
MANIFESTS = {
    "0D": "98bce7b2326a1f78a8f564fe827014939e2aa5473a5d780e1501aab53a7dcf68",
    "1D": "5516a0d0425f6fd8dbad08715520085ee0b654ba965b94f818e4daeaee682a3a",
    "3D": "654a7cbe3463ca1cd1775d5010c17589fec9d715db1ad4cb280bbbdf34fa0041",
}
OUTER = "31222c2eb2fd212308d8768322a38a407d2b81281f72fac9ef9be5bd72d48bbe"
GENERATION = "2d2e591cfda9054bad68acc2f6ed514d159fc6ca863db12e0b8741e18dc80516"
PORTS = {"0D": [0, 2], "1D": [0, 1], "3D": [1, 2]}
ROOTS = {"0D": "native-0d-pressure-output/", "1D": "native-1d-pressure-output/", "3D": "pressure-output/"}
ARMS = {"base": (0., 0.)}
for j in range(2):
    for label, delta in (("plus", .01), ("minus", -.01), ("plus_half", .005), ("minus_half", -.005)):
        ARMS[f"p{j}_{label}"] = tuple(delta if k == j else 0. for k in range(2))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_zip(path, expected):
    path = Path(path)
    require(path.stat().st_size <= 8*1024*1024, "unexpected archive size")
    data = path.read_bytes()
    require(sha(data) == expected, "archive SHA-256 mismatch: " + path.name)
    z = ZipFile(io.BytesIO(data))
    infos = z.infolist()
    require(len(infos) == len({x.filename for x in infos}) and len(infos) <= 1024
            and sum(x.file_size for x in infos) <= 128*1024*1024, "invalid archive inventory")
    return z


def read_json(z, name):
    return json.loads(z.read(name))


def close(a, b, atol, rtol, label):
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.all(abs(a-b) <= atol + rtol*np.maximum(abs(a), abs(b))), label)


def check_manifest(z, domain):
    root = ROOTS[domain]
    raw = z.read(root+"manifest.json")
    require(sha(raw) == MANIFESTS[domain], "producer manifest hash mismatch: " + domain)
    m = json.loads(raw)
    require(m["schema"] == f"eonmedimage.retained-native-{domain.lower()}-pressure-response"
            and m["version"] == 1, "wrong producer manifest schema")
    files = {name[len(root):]: sha(z.read(name)) for name in z.namelist()
             if name.startswith(root) and not name.endswith("/") and name != root+"manifest.json"}
    require(m["files"] == files, "producer file inventory mismatch: " + domain)
    return read_json(z, root+"report.json"), len(files)


def source(prior):
    raw = prior.read("active-window/checkpoint.txt")
    require(sha(raw) == OUTER, "outer source mismatch")
    x = shlex.split(raw.decode())
    require(x[:2] == ["EONCOUPLE", "1"] and x[3:5] == ["3", "3"] and len(x) == 29,
            "wrong outer topology")
    for i, name, ports in ((5, "0D_to_1D", "0 0 1 0"), (12, "1D_to_3D", "1 1 2 0"),
                           (19, "3D_to_0D", "2 1 0 1")):
        require(x[i] == name and x[i+2:i+7] == ["2", *ports.split()], "wrong outer port ordering")
    t = float(x[2]); p = np.array([float(x[i]) for i in (6, 13, 20)])
    require(t == .00625 and np.isfinite(p).all(), "wrong source clock or pressures")
    e = read_json(prior, "axial-audit.json")
    generation = e["generation_files"]
    require(e["ledger_passed"] and e["axial_action"]["passed"] and e["dt_s"] == t
            and e["ranks"] == 1 and sha(json.dumps(generation, sort_keys=True,
            separators=(",", ":")).encode()) == GENERATION, "unqualified original generation")
    for name, digest in generation.items():
        require(sha(prior.read("accepted-trial/"+e["accepted_generation"]+"/"+name)) == digest,
                "original generation file mismatch")
    return t, p, x[-3:], e


def zero(raw):
    x = shlex.split(raw)
    require(x[:2] == ["CARDIO0D", "1"], "wrong 0D checkpoint")
    t = float(x[3]); ports = np.array(x[6:8], float)*133.322387415
    k = 8; fields = []
    for _ in range(7):
        n = int(x[k]); fields.append(np.array(x[k+1:k+1+n], float)); k += n+1
    require(k == len(x) and [len(a) for a in fields[:5]] == [5,5,4,0,0]
            and all(np.isfinite(a).all() for a in fields) and float(x[4]) == 0,
            "wrong native 0D state")
    return t, ports, fields[0]*133.322387415, fields[1]*1e-6, fields[2]*1e-6


def one(raw):
    x = shlex.split(raw)
    require(x[:2] == ["EON1D", "1"] and x[8] == "1", "wrong 1D checkpoint")
    n = int(x[10]); area = np.array(x[11:11+n], float)
    require(n >= 4 and np.isfinite(area).all() and np.all(area > 0), "invalid FV area")
    return float(x[3]), area, float(x[6])


def flux_zero(f, t, volumes, p):
    pulse = f["pump"]; age = (t-pulse["onset_s"]) % f["period_s"]
    rise, fall = pulse["rise_s"], pulse["fall_s"]
    a = (1-math.cos(math.pi*age/rise))/2 if age < rise else (1+math.cos(math.pi*(age-rise)/fall))/2 if age < rise+fall else 0.
    keys = ("pump", "arterial", "venous")
    pressure = (volumes-np.array([f[k]["reference_volume_m3"] for k in keys]))/np.array([f[k]["compliance_m3_pa"] for k in keys])
    pressure[0] *= 1+a*pulse["active_to_passive_elastance_ratio"]
    vent, art, ven = pressure
    flows = np.array([(art-p[0])/f["proximal_resistance_pa_s_m3"],
                      (p[1]-ven)/f["distal_resistance_pa_s_m3"],
                      max(ven-vent, 0.)/f["mitral_resistance_pa_s_m3"],
                      max(vent-art, 0.)/f["aortic_resistance_pa_s_m3"]])
    return np.r_[p, pressure], flows


def low_window(z, domain, arm, receipt, payload, fixture, cfg, t, h, command):
    root = ROOTS[domain]+arm+"/"
    terms = []; error = 0.; clock = t
    if domain == "0D":
        _, _, _, v, _ = zero(payload[0]); v = v[2:]; v0 = math.fsum(v)
        require(receipt["rollback_exact"] and receipt["trace_endpoint_exact"] and receipt["substeps"] > 0,
                "missing native 0D rollback")
        for i in range(1, receipt["substeps"]+1):
            end, p, pn, w, qn = zero(z.read(root+f"step-{i}.txt").decode()); w = w[2:]
            dt = end-clock
            require(0 < dt <= fixture["max_0d_substep_s"]+1e-16 and np.all(w > 0), "invalid BE step")
            close(p, command, 1e-10, 1e-13, "0D pressure command")
            pressures, q = flux_zero(fixture, end, w, command)
            close(pn, pressures, 1e-9, 1e-10, "0D pressure law")
            close(qn, q, 1e-15, 1e-10, "0D branch law")
            prox, dist, mitral, aortic = q
            residual = w-v-dt*np.array([mitral-aortic, aortic-prox, dist-mitral])
            error = max(error, float(np.max(abs(residual))))
            terms.append(dt*np.array([-prox, dist])); v = w; clock = end
        require(z.read(root+"macro-final.txt") == z.read(root+f"step-{receipt['substeps']}.txt"), "0D endpoint mismatch")
        v1 = math.fsum(v); native = receipt["native_inward_m3"]; bound = 1e-16+1e-10*v0
    else:
        adapter = shlex.split(payload[1]); require(adapter[:2] == ["CARDIO1D", "1"], "wrong 1D adapter")
        _, area, _ = one(adapter[-1]); dx = cfg["network"][0]["L"]/len(area)
        v0 = v = math.fsum(area*dx)
        rows = [json.loads(x) for x in z.read(root+"substeps.jsonl").splitlines()]
        require(len(rows) == receipt["substeps"] and rows and receipt["endpoint_restore_exact"]
                and receipt["source_restore_exact"], "missing native 1D trace")
        for row in rows:
            dt = float(row["dt_s"]); end = row["end_s"]
            require(row["start_s"] == clock and 0 < dt and clock < end <= t+h, "invalid FV step")
            inward = []
            for j, port in enumerate(row["ports"]):
                require(port["node"] == j+1, "wrong 1D port order")
                a0, beta, rho, ai, qi = (port[k] for k in ("face_reference_area_m2", "beta_pa", "rho_kg_m3", "interior_area_m2", "interior_axial_flow_m3_s"))
                require(min(a0,beta,rho,ai) > 0, "invalid wall operands")
                sign = (-1,1)[j]; rr = 1+(command[j]-port["external_pressure_pa"]-port["diastolic_pressure_pa"])/beta
                require(rr > 0, "invalid pressure branch")
                A = a0*rr**2; ci = math.sqrt(beta*math.sqrt(ai/a0)/(2*rho)); c = math.sqrt(beta*rr/(2*rho))
                ui = sign*qi/ai; u = ui+4*(ci-c)
                require(abs(ui) < ci and abs(u) < c, "non-subcritical FV face")
                close(A, port["star_area_m2"], 2e-12*a0, 0, "1D star area")
                close(A*u, port["native_outward_flow_m3_s"], 2e-12*A*max(ci,c), 0, "1D characteristic flow")
                inward.append(-A*u)
            area = np.array(row["end_area_m2"], float); require(np.all(area > 0), "invalid endpoint area")
            after = math.fsum(area*dx); error = max(error, abs(after-v-dt*sum(inward)))
            terms.append(dt*np.array(inward)); v = after; clock = end
        end, final_area, final_volume = one(z.read(root+"final.txt").decode())
        require(end == t+h and np.array_equal(final_area, area), "1D endpoint mismatch")
        close(final_volume, v, 1e-18, 1e-10, "1D endpoint volume")
        v1 = v; native = [-x["outward_m3"] for x in receipt["native_ports"]]; bound = 1e-18+1e-10*max(v0,v1)
    require(clock == t+h and error <= bound, "native substep balance failed")
    integral = np.array([math.fsum(x[j] for x in terms) for j in range(2)])
    close(integral, native, 1e-18, 1e-9, "native window flux")
    require(abs(math.fsum([v1,-v0,*(-integral)])) <= bound, "native window balance failed")
    return integral/h, error


def mesh(prior):
    lines = prior.read("active-evidence/ale/fluid.msh").decode().splitlines()
    require(lines[lines.index("$MeshFormat")+1].split()[:2] == ["2.2","0"], "expected Gmsh ASCII 2.2")
    j = lines.index("$Nodes"); n = int(lines[j+1]); pts = {}
    for line in lines[j+2:j+2+n]:
        v = line.split(); pts[int(v[0])] = np.array(v[1:],float)
    j = lines.index("$Elements"); ne = int(lines[j+1]); caps = {1:[],2:[]}; tets=[]
    for line in lines[j+2:j+2+ne]:
        v = list(map(int,line.split())); typ, ntags = v[1:3]; tag = v[3]; ids = v[3+ntags:]
        if typ == 2 and tag in caps: caps[tag].append(ids)
        if typ == 4: tets.append(ids)
    require(len(pts)==n and all(caps.values()) and tets,"incomplete fluid mesh")
    return pts, caps, tets


def fluid_volume(geometry, ids, physical):
    pts, _, tets = geometry
    lookup = {k:i for i,k in enumerate(ids)}
    x = {k:v+physical[lookup[k],4:7] for k,v in pts.items()}
    return math.fsum(abs(np.linalg.det(np.array([x[k]-x[ns[0]] for k in ns[1:]])))/6 for ns in tets)


def original_fluid_volume(prior, evidence, geometry, t):
    rel = "accepted-trial/"+evidence["accepted_generation"]
    path = str(Path(rel).parent.parent/"field_axial_step1_rank0_maps.csv")
    raw = prior.read(path)
    require(sha(raw)==evidence["diagnostic_files"]["field_axial_step1_rank0_maps.csv"],"original node map hash mismatch")
    ids = [int(r["node"]) for r in csv.DictReader(io.StringIO(raw.decode())) if int(r["component"])==0]
    require(len(ids)==len(set(ids)) and set(geometry[0]).issubset(ids),"invalid original node order")
    with h5py.File(io.BytesIO(prior.read(rel+"/state_rank0.h5")),"r") as f:
        require(f["clock"][0]==t and int(f["metadata"][8])==1,"wrong original native clock")
        physical=f["physical"][...].reshape(len(ids),10)
    require(np.isfinite(physical).all(),"nonfinite original FSI field")
    return fluid_volume(geometry,ids,physical)


def three_window(z, row, ids, geometry, t, h, V0):
    rel = row["generation"]
    require(re.fullmatch(r"trials/trial-[0-9]+/checkpoint/generation_[0-9]+",rel) is not None,"invalid generation path")
    root = "retained-work/"+rel+"/"
    require(set(row["generation_files"]) == {"manifest","state_rank0.h5"},"wrong generation inventory")
    for name, digest in row["generation_files"].items():
        require(sha(z.read(root+name)) == digest,"native HDF5 generation hash mismatch")
    with h5py.File(io.BytesIO(z.read(root+"state_rank0.h5")),"r") as f:
        require(set(f)=={"metadata","clock","physical","solid_displacement","reduced","rigid"}
                and f["clock"][0]==t+h and int(f["metadata"][8])==2,"wrong FSI generation clock")
        a=f["physical"][...].reshape(len(ids),10)
    require(np.isfinite(a).all(),"nonfinite FSI field")
    pts,caps,tets = geometry; lookup={k:i for i,k in enumerate(ids)}
    x={k:v+a[lookup[k],4:7] for k,v in pts.items()}; u={k:a[lookup[k],0] for k in pts}
    inward=[]
    for tag,faces in caps.items():
        sign=(-1,1)[tag-1]; terms=[]; areas=[]
        for ns in faces:
            y=np.array([x[k] for k in ns]); require(np.ptp(y[:,0])==0,"nonplanar cap")
            owners=[set(tet)-set(ns) for tet in tets if set(ns).issubset(tet)]
            require(len(owners)==1 and len(owners[0])==1 and sign*(x[next(iter(owners[0]))][0]-y[0,0])<0,"wrong outward normal")
            area=np.linalg.norm(np.cross(y[1]-y[0],y[2]-y[0]))/2
            require(area>0,"invalid cap area"); areas.append(area)
            terms.append(-sign*area*math.fsum(u[k] for k in ns)/3)
        q=math.fsum(terms); port=row["ports"][tag-1]
        require(port["tag"]==tag,"wrong 3D port order")
        close(math.fsum(areas),port["area_m2"],1e-15,1e-9,"native cap area")
        close(q,-port["outward_flow_m3_s"],1e-14,1e-9,"native cap flux")
        inward.append(q)
    V=fluid_volume(geometry,ids,a)
    close(V0,row["independent_volume_before_m3"],1e-15,1e-9,"original fluid volume")
    close(V,row["independent_volume_after_m3"],1e-15,1e-9,"native fluid volume")
    defect=abs(V-V0-h*sum(inward))
    require(defect<=1e-11+.03*h*sum(abs(v) for v in inward),"3D window balance failed")
    return np.array(inward), defect


def derivatives(samples, half):
    p0,q0=samples["base"]; columns=[]
    for j in range(2):
        suffix="_half" if half else ""
        pp,qp=samples[f"p{j}_plus"+suffix]; pm,qm=samples[f"p{j}_minus"+suffix]
        # Fit a quadratic to the three distinct representable commands.
        x=np.array([pm[j]-p0[j],0.,pp[j]-p0[j]])
        require(x[0]<0<x[2],"unresolved pressure perturbation")
        weights=np.linalg.solve(np.vstack([np.ones(3),x,x*x]),[0.,1.,0.])
        columns.append(weights@np.stack([qm-q0,np.zeros(2),qp-q0]))
    return np.column_stack(columns)


def review(prior, packages):
    t,p,payload,e=source(prior); h=t
    fixture=read_json(prior,"active-evidence/fixture.json"); cfg=read_json(prior,"active-evidence/native/cardio1d.yaml")
    require(set(packages)==set(PORTS),"all three producer archives required")
    J=np.zeros((3,3)); R=np.zeros(3); details={}
    for domain in PORTS:
        z=packages[domain]
        root=ROOTS[domain]; report,count=check_manifest(z,domain)
        require(report["source_unchanged"] is True and report["source_generation_files"]==e["generation_files"]
                and report["source_generation"]==e["accepted_generation"] and set(report["cases"])==set(ARMS),"producer source identity mismatch")
        ix=PORTS[domain]; local=p[ix]; samples={}; maxerr=balance=0.
        if domain=="3D":
            ids=list(map(int,z.read(root+"node_ids.txt").split())); require(len(ids)==len(set(ids)),"duplicate native node")
            geometry=mesh(prior); V0=original_fluid_volume(prior,e,geometry,t); raw={r["arm"]:r for r in map(json.loads,z.read(root+"trials.jsonl").splitlines())}
            require(set(raw)==set(ARMS),"incomplete raw 3D receipts")
        for arm,delta in ARMS.items():
            case=report["cases"][arm]; receipt=case if domain=="3D" else read_json(z,root+arm+"/receipt.json")
            require(receipt["state"]=="ACCEPTED" and receipt["start_s"]==t and receipt["duration_s"]==h,"native trial rejected or wrong clock")
            command=local+np.array(delta); require(np.array_equal(receipt["pressure_pa"],command),"wrong paired pressure command")
            if domain=="3D":
                require(all(case[k]==v for k,v in raw[arm].items()),"3D raw receipt mismatch")
                q,b=three_window(z,case,ids,geometry,t,h,V0); expected=case["independent_inward_flow_m3_s"]
            else:
                require(receipt==case["receipt"] and receipt["source_unchanged"] is True and receipt["end_s"]==t+h,"low-dimensional raw receipt mismatch")
                q,b=low_window(z,domain,arm,receipt,payload,fixture,cfg,t,h,command); expected=case["independent_audit"]["mean_inward_flow_m3_s"]
            close(q,expected,1e-20,1e-10,"independent mean flow differs from producer")
            maxerr=max(maxerr,float(np.max(abs(q-expected))));balance=max(balance,b);samples[arm]=(command,q)
        if domain!="3D":
            require(report["record"]["screen"]["screen_passed"] is True,"producer screen not qualified")
        full,half=derivatives(samples,False),derivatives(samples,True)
        reference=(report["response"]["half_dq_dp_m3_s_pa"] if domain=="3D" else report["record"]["screen"]["qualified_mean_flow_jacobian"])
        close(half,reference,1e-18,1e-9,"independent derivative differs from producer")
        require(np.all(abs(full-half)<=1e-12+.05*np.maximum(abs(full),abs(half))),"two-amplitude disagreement")
        J[np.ix_(ix,ix)]+=half;R[ix]+=samples["base"][1]
        details[domain]={"arms":len(samples),"manifest_files":count,"max_raw_mean_disagreement_m3_s":maxerr,"max_substep_or_window_balance_defect_m3":balance,"half_jacobian":half.tolist()}
    s=np.linalg.svd(J,compute_uv=False);require(s[-1]>0,"singular assembled matrix")
    return {"schema":"eonmedimage.independent-ring-archive-review","version":1,"source_outer_sha256":OUTER,"source_generation_sha256":GENERATION,"duration_s":h,"domains":details,"jacobian_m3_s_pa":J.tolist(),"residual_m3_s":R.tolist(),"condition_number":float(s[0]/s[-1]),"first_linearized_candidate_pa":(p+np.linalg.solve(J,-R)).tolist(),"archive_sha256":ARCHIVES,"producer_manifest_sha256":MANIFESTS,"native_runs_performed":0,"nonlinear_closure_qualified":False,"native_restart_qualified":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","zero","one","three"):p.add_argument(name,type=Path)
    a=p.parse_args()
    with checked_zip(a.prior,ARCHIVES["prior"]) as prior, checked_zip(a.zero,ARCHIVES["0D"]) as zero_archive, checked_zip(a.one,ARCHIVES["1D"]) as one_archive, checked_zip(a.three,ARCHIVES["3D"]) as three_archive:
        print(json.dumps(review(prior,{"0D":zero_archive,"1D":one_archive,"3D":three_archive}),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
