"""Independent review of one new accepted native conforming BE diagnostic window.

Reads raw matrix-free/element/central-difference operands, the native trial
and test map, and existing signed interface power operands. Never launches
a solver. The qualification is limited to the explicitly selected first
window and axial velocity direction, not a general coupled Floquet result.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

EPSILON = 1e-6
ASSEMBLED_REL = 1e-11
CENTRAL_REL = 5e-7
HEADERS = {
    "rows": "global_row,state,direction,matrixfree,assembled,central",
    "maps": "node,component,column,test_row,trial_weight",
    "structure": "global_row,node,component,x,y,z",
    "terms": "cell,slot,global_row,weight,r_plus,r_minus,element_jv",
    "power": "source,entity,node,component,velocity,fluid_residual,fluid_term,solid_residual,solid_term",
    "sums": "step,time,accepted_dt,evaluation_time,rank,ranks,side,count,local_fp64,local_compensated,abs_sum,mpi_fp64,mpi_net_fp64",
}


def _read(path, kind):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing safe diagnostic file: "+str(path))
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADERS[kind].split(","):
            raise ValueError("diagnostic CSV schema mismatch: "+str(path))
        out = list(reader)
    if any(None in row or any(v is None or v=="" for v in row.values()) for row in out):
        raise ValueError("incomplete diagnostic CSV record")
    return out


def num(row,key):
    x=float(row[key])
    if not math.isfinite(x):
        raise ValueError("nonfinite diagnostic operand")
    return x


def integer(row,key):
    return int(row[key])


def close(a,b,scale=None):
    # Comparison of duplicate stored sums, not the physical acceptance gate.
    return abs(a-b) <= 1e-13 + 2e-11*max(abs(a),abs(b),abs(scale or 0.))


def unique(table,key,value):
    if key in table:
        raise ValueError("duplicate diagnostic identity")
    table[key]=value


def expected_map(points,fluid,solid,mesh_fixed,solid_fixed):
    """Independent physical topology/constraint contract for this fixture.

    Cells use 1-based joined IDs. Free velocity trace aliases are tied only
    to the corresponding solid velocity, mesh trace tests are discarded.
    """
    fluid_ids=set(np.asarray(fluid).ravel().tolist())
    solid_ids=set(np.asarray(solid).ravel().tolist())
    shared=fluid_ids & solid_ids
    if fluid_ids|solid_ids != set(range(1,len(points)+1)):
        raise ValueError("incomplete joined topology")
    keys={}
    for n in range(1,len(points)+1):
        for c in range(10):
            if c>=7:
                key=(n,c) if n in solid_ids and (n,c-7) not in solid_fixed else None
                keys[n,c]=(key,False)
            elif n not in fluid_ids:
                keys[n,c]=(None,False)
            elif c<3 and n in shared:
                keys[n,c]=((n,c+7) if (n,c) not in solid_fixed else None,False)
            elif c>=4 and n in shared:
                key=(n,c+3) if (n,c-4) not in solid_fixed else None
                if ((n,c-4) in mesh_fixed)!=((n,c-4) in solid_fixed):
                    # A shared trace may be interior to both boundaries; if
                    # fixed by one side only, this reviewed contract is invalid.
                    raise ValueError("incompatible shared trace constraint")
                keys[n,c]=(key,True)
            elif c>=4 and (n,c-4) in mesh_fixed:
                keys[n,c]=(None,False)
            else:
                keys[n,c]=((n,c),False)
    return keys,shared


def audit_action(shards,points,fluid,solid,mesh_fixed,solid_fixed,dt,physical=None):
    expected,shared=expected_map(points,fluid,solid,mesh_fixed,solid_fixed)
    rows,mapping,structure,terms={},{},{},{}
    row_owner,node_owner={},{}
    for rank,s in enumerate(shards):
        for r in s["rows"]:
            i=integer(r,"global_row")
            unique(rows,i,{k:num(r,k) for k in ("state","direction","matrixfree","assembled","central")})
            row_owner[i]=rank
        for r in s["maps"]:
            n,c=integer(r,"node"),integer(r,"component")
            unique(mapping,(n,c),(integer(r,"column"),integer(r,"test_row"),num(r,"trial_weight")))
            if node_owner.setdefault(n,rank)!=rank:
                raise ValueError("split physical node owner")
        for r in s["structure"]:
            i,n,c=integer(r,"global_row"),integer(r,"node"),integer(r,"component")
            unique(structure,i,(rank,n,c,np.array([num(r,k) for k in ("x","y","z")])))
        for r in s["terms"]:
            k=(integer(r,"cell"),integer(r,"slot"))
            unique(terms,k,(integer(r,"global_row"),num(r,"weight"),
                           num(r,"r_plus"),num(r,"r_minus"),num(r,"element_jv")))
    if not rows or set(rows)!=set(range(len(rows))) or set(mapping)!=set(expected):
        raise ValueError("incomplete global row or physical map coverage")
    key_to_row={}
    for slot,(key,trace) in expected.items():
        col,test,w=mapping[slot]
        if key is None:
            if (col,test,w)!=(-1,-1,0.):
                raise ValueError("inactive or fixed DOF has a trial/test row")
            continue
        if col not in rows or test!=(-1 if trace else col) or w!=(dt if trace else 1.):
            raise ValueError("invalid conforming trial/test mapping")
        if key_to_row.setdefault(key,col)!=col or row_owner[col]!=node_owner[slot[0]]:
            raise ValueError("unexpected alias or row ownership")
        if physical is not None and not trace and not close(rows[col]["state"],float(physical[slot[0]-1,slot[1]])):
            raise ValueError("reduced base state differs from accepted physical field")
    if len(key_to_row)!=len(rows) or set(key_to_row.values())!=set(rows):
        raise ValueError("unexplained independent row alias or omission")
    expected_structure={row:(n,c-7) for (n,c),row in key_to_row.items() if c>=7}
    if set(structure)!=set(expected_structure):
        raise ValueError("incomplete independent structure direction")
    for i,r in rows.items():
        want=0.
        if i in expected_structure:
            rank,n,c,x=structure[i]
            if (n,c)!=expected_structure[i] or rank!=row_owner[i] or not np.array_equal(x,points[n-1]):
                raise ValueError("structure reference identity mismatch")
            want=(0.,-x[2],x[1])[c]
        if r["direction"]!=want:
            raise ValueError("wrong axial rotation perturbation")
    cells=[(t,0,7) for t in fluid]+[(t,7,3) for t in solid]
    expected_terms={}
    for entity,(cell,start,width) in enumerate(cells,1):
        for a,n in enumerate(cell):
            for c in range(width):
                test=mapping[int(n),start+c][1]
                if test>=0:
                    expected_terms[entity,a*width+c]=test
    if set(terms)!=set(expected_terms):
        raise ValueError("incomplete or extra element test operands")
    jparts,fdparts=defaultdict(list),defaultdict(list)
    for key,(i,w,rp,rm,jv) in terms.items():
        if i!=expected_terms[key] or w!=1.:
            raise ValueError("unexpected element test projection")
        jparts[i].append(w*jv)
        fdparts[i].append(w*(rp-rm)/(2*EPSILON))
    action=[];assembled=[];central=[];direction=[]
    for i in range(len(rows)):
        r=rows[i]
        j,fd=math.fsum(jparts[i]),math.fsum(fdparts[i])
        if not close(j,r["assembled"],math.fsum(abs(v) for v in jparts[i])) or not close(fd,r["central"],math.fsum(abs(v) for v in fdparts[i])):
            raise ValueError("native action receipt differs from raw element reassembly")
        action.append(r["matrixfree"]);assembled.append(j);central.append(fd);direction.append(r["direction"])
    a,j,d,v=map(np.asarray,(action,assembled,central,direction))
    norm=float(np.linalg.norm(a))
    if not math.isfinite(norm) or norm<=0 or np.linalg.norm(v)<=0:
        raise ValueError("empty or nonfinite axial action")
    err_j=float(np.linalg.norm(j-a)/norm)
    err_fd=float(np.linalg.norm(d-a)/norm)
    return {"rows":len(rows),"element_test_operands":len(terms),
            "direction_l2":float(np.linalg.norm(v)),"action_l2":norm,
            "assembled_relative_error":err_j,"central_relative_error":err_fd,
            "passed":bool(err_j<=ASSEMBLED_REL and err_fd<=CENTRAL_REL)}


def audit_power(shards,points,fluid,solid,physical,solid_fixed,dt):
    """Use native signed weak residual operands, not reconstructed Cauchy stress."""
    shared=set(np.asarray(fluid).ravel())&set(np.asarray(solid).ravel())
    cells=list(fluid)+list(solid)
    expected={(e,int(n),c) for e,cell in enumerate(cells,1) for n in cell if n in shared for c in range(3)}
    observed={}
    totals=[]
    for rank,s in enumerate(shards):
        fvals=[];svals=[]
        for r in s["power"]:
            e,n,c=integer(r,"entity"),integer(r,"node"),integer(r,"component")
            key=(e,n,c)
            if r["source"]!="cell" or key not in expected:
                raise ValueError("unexpected native interface operand")
            v,fr,sr=num(r,"velocity"),num(r,"fluid_residual"),num(r,"solid_residual")
            if not close(v,float(physical[n-1,c])) or not close(v,float(physical[n-1,c+7])):
                raise ValueError("interface operand velocity differs from accepted trace")
            if (e<=len(fluid) and sr!=0.) or (e>len(fluid) and fr!=0.):
                raise ValueError("inactive side residual is nonzero")
            fv,sv=-fr*v,sr*v
            if not close(fv,num(r,"fluid_term")) or not close(sv,num(r,"solid_term")):
                raise ValueError("native power term sign/product mismatch")
            fvals.append(fv);svals.append(sv)
            unique(observed,key,(fr,sr))
        sums={}
        for r in s["sums"]:
            side=r["side"]
            if side not in ("fluid","solid") or (integer(r,"step"),integer(r,"rank"),integer(r,"ranks"))!=(1,rank,len(shards)) or any(num(r,k)!=dt for k in ("time","accepted_dt","evaluation_time")):
                raise ValueError("native power summary stage mismatch")
            unique(sums,side,r)
        if set(sums)!={"fluid","solid"}:
            raise ValueError("incomplete power summaries")
        for side,values in (("fluid",fvals),("solid",svals)):
            r=sums[side];total=math.fsum(values);mag=math.fsum(abs(x) for x in values)
            if integer(r,"count")!=len(values) or not all(close(num(r,k),total,mag) for k in ("local_fp64","local_compensated")) or not close(num(r,"abs_sum"),mag):
                raise ValueError("native local power summary differs")
        totals.append((math.fsum(fvals),math.fsum(svals),sums))
    if set(observed)!=expected:
        raise ValueError("incomplete interface cell/node/component coverage")
    fp=math.fsum(x[0] for x in totals);sp=math.fsum(x[1] for x in totals)
    for _,_,sums in totals:
        for side,total in (("fluid",fp),("solid",sp)):
            if not close(num(sums[side],"mpi_fp64"),total) or not close(num(sums[side],"mpi_net_fp64"),sp-fp):
                raise ValueError("native global power summary differs")
    f=np.zeros_like(points,dtype=float);s=np.zeros_like(f)
    for (_,n,c),(fr,sr) in observed.items():
        f[n-1,c]-=fr;s[n-1,c]+=sr
    pos=points+physical[:,4:7]
    force_balance=s-f
    free=force_balance.copy()
    for n,c in solid_fixed:
        free[n-1,c]=0.
    return {"interface_operands":len(observed),"fluid_power_w":fp,"solid_required_power_w":sp,
            "power_difference_w":sp-fp,
            "fluid_on_solid_weak_moment_nm":np.cross(pos,f).sum(axis=0).tolist(),
            "solid_required_weak_moment_nm":np.cross(pos,s).sum(axis=0).tolist(),
            "free_interface_residual_moment_nm":np.cross(pos,free).sum(axis=0).tolist(),
            "free_interface_residual_l2_n":float(np.linalg.norm(free)),
            "native_power_operands_reconstructed":True,
            "moment_acceptance":"not_gated: no reviewed moment tolerance or complete angular momentum ledger"}


def audit_first_window(root,workspace,segment,ranks):
    from active_cycle_resume import fixture_identity,validate_payload,_gen_files,_files,_safe
    from active_torsion_audit import joined_reference
    from active_cycle_audit import load_states
    from eonmedimage.exchange.bundle import digest
    import meshio
    root,workspace,segment=map(lambda p:Path(p).resolve(),(root,workspace,segment))
    if type(ranks)!=int or not 1<=ranks<=128:
        raise ValueError("explicit rank count required")
    f,identity=fixture_identity(root);identity["ranks"]=ranks
    meta,_,ledger=validate_payload(segment,f,identity,0,1)
    if (meta["accepted_windows"],meta["rejected_attempts"])!=(1,0):
        raise ValueError("this diagnostic requires exactly one unretried accepted window")
    dt=f["period_s"]/f["phases"]
    rel=meta["native_generation"]
    generation=_gen_files(workspace,rel,ranks,dt)
    trial=_safe((workspace/rel).parent.parent,workspace)
    if (workspace/rel/"manifest").read_text().split()[2]!="1":
        raise ValueError("diagnostic must be bound to accepted native step one")
    before_segment=_files(segment)
    sources=identity["inputs"]
    points,solid_map=joined_reference(root)
    fm=meshio.read(root/"ale/fluid.msh");sm=meshio.read(root/"ale/solid.msh")
    fluid=fm.get_cells_type("tetra")+1
    solid=solid_map[sm.get_cells_type("tetra")]+1
    spec=json.loads((root/"ale/reviewed-spec.json").read_text())
    if any(p["axis"]!=0 for p in spec["ports"]):
        raise ValueError("only x-axis reviewed caps supported")
    support=f.get("circumferential_support")
    if support is not None and (support["axis"]!=0 or support["center_lps_m"]!=[0.,0.,0.]):
        raise ValueError("axial direction must match the reviewed origin")
    cfg=json.loads((root/"ale/case.yaml").read_text())["fsi"]["domains"]
    def constraints(mesh,mapping,entries):
        faces=mesh.get_cells_type("triangle");tags=mesh.get_cell_data("gmsh:physical","triangle")
        return {(int(mapping[n]),c) for e in entries for n in np.unique(faces[tags==e["tag"]]) for c in e["components"]}
    mesh_fixed=constraints(fm,np.arange(len(fm.points))+1,cfg["mesh_constraints"])
    solid_fixed=constraints(sm,solid_map+1,cfg["solid_constraints"])
    native=json.loads((root/"native/cardio1d.yaml").read_text())
    state,names,_=load_states(segment,{**f,"cycles":1,"phases":1,"period_s":dt},native,len(points))
    index={n:i for i,n in enumerate(names)}
    physical=state[0,[index[f"3d.node.{n}.physical.{c}"] for n in range(1,len(points)+1) for c in range(10)]].reshape(-1,10)
    files={}
    shards=[]
    for rank in range(ranks):
        p={}
        for kind in ("rows","maps","structure","terms","power","sums"):
            prefix=f"field_axial_step1_rank{rank}_" if kind not in ("power","sums") else f"field_power_step1_rank{rank}_"
            name=prefix+("terms" if kind=="power" else kind)+".csv"
            path=_safe(trial/name,workspace)
            files[name]=digest(path);p[kind]=_read(path,kind)
        shards.append(p)
    a=audit_action(shards,points,fluid,solid,mesh_fixed,solid_fixed,dt,physical)
    p=audit_power(shards,points,fluid,solid,physical,solid_fixed,dt)
    if (_files(segment)!=before_segment or _gen_files(workspace,rel,ranks,dt)!=generation
        or any(digest(trial/n)!=h for n,h in files.items()) or fixture_identity(root)[1]["inputs"]!=sources):
        raise ValueError("source or native evidence changed during review")
    return {"schema":"eonmedimage.native-first-window-axial-audit","version":1,
            "source_inputs":sources,"accepted_generation":rel,"generation_files":generation,
            "segment_files":before_segment,"diagnostic_files":files,"ranks":ranks,"dt_s":dt,
            "ledger_passed":ledger["passed"],"axial_action":a,"interface":p,
            "scope":"one accepted conforming external BE window, native directional tangent parity and weak interface operands; not a global angular momentum certificate"}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fixture",type=Path);ap.add_argument("workspace",type=Path)
    ap.add_argument("segment",type=Path);ap.add_argument("--ranks",type=int,required=True)
    args=ap.parse_args()
    report=audit_first_window(args.fixture,args.workspace,args.segment,args.ranks)
    print(json.dumps(report,indent=2,allow_nan=False))
    if not report["axial_action"]["passed"]:
        raise SystemExit("native axial action parity failed")
