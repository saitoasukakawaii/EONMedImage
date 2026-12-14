"""Reconstruct independent kinematic chart on the retained native step-one state.

No solver or native checkpoint writer. The package is a frozen diagnostic
chart, not a set of admissible arbitrary DAE restart directions.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from active_perturbation_probe_audit import verify_prior,h5_state,phase_rows,bind_observed_h5
from active_torsion_audit import joined_reference
from active_evidence_review import _inventory,_json
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.state_chart import StateChart,expand,gather_aliases

SCHEMA="eonmedimage.native-kinematic-state-chart"
VELOCITY_EPS=1e-5
GEOMETRY_EPS=1e-8


def source_chart(prior):
    import meshio
    import h5py
    prior=Path(prior)
    source=prior/"active-evidence"
    evidence=verify_prior(prior)
    points,solid_map=joined_reference(source)
    f=meshio.read(source/"ale/fluid.msh");s=meshio.read(source/"ale/solid.msh")
    fc=f.get_cells_type("tetra");sc=solid_map[s.get_cells_type("tetra")]
    ff=f.get_cells_type("triangle");ft=f.get_cell_data("gmsh:physical","triangle")
    sf=s.get_cells_type("triangle");st=s.get_cell_data("gmsh:physical","triangle")
    spec=_json(source/"ale/case.yaml")["fsi"]["domains"]
    if (spec.get("fluid_constraints")!=[] or spec.get("mesh_interface_overrides_constraints",False)
        or spec.get("interface","matching")!="matching"):
        raise ValueError("only qualified matching unconstrained fluid velocity layout")
    def fixed(entries,faces,tags,ids):
        out=set()
        for row in entries:
            if row["components"]!=[0] or not np.any(tags==row["tag"]):
                raise ValueError("expected reviewed fixed-normal full caps")
            out.update((int(ids[i]),0) for i in np.unique(faces[tags==row["tag"]]))
        return out
    chart=StateChart(points,fc,sc,
        fixed(spec["mesh_constraints"],ff,ft,np.arange(len(f.points))),
        fixed(spec["solid_constraints"],sf,st,solid_map),
        {tag:ff[ft==tag] for tag in (1,2)})
    if chart.shared!=set(np.unique(ff[ft==3])) or chart.shared!=set(solid_map[np.unique(sf[st==13])]):
        raise ValueError("joined topology does not match interface tags")
    work=prior/"accepted-trial";rel=evidence["accepted_generation"];t=evidence["dt_s"]
    trial=(work/rel).parent.parent
    with (trial/"field_axial_step1_rank0_maps.csv").open(newline="") as h:
        data=list(csv.DictReader(h))
    mapping={(int(x["node"]),int(x["component"])):(int(x["column"]),int(x["test_row"]),float(x["trial_weight"])) for x in data}
    if len(data)!=len(mapping):raise ValueError("duplicate native slot")
    native=chart.native_rows(mapping,t)
    state,files=h5_state(work,rel,t,len(points),native["native_rows"])
    if files!=evidence["generation_files"]:raise ValueError("source generation identity mismatch")
    # The original step-one action receipt includes each physical owned-node
    # map entry, in the exact checkpoint order. Do not assume global-ID order.
    ids=[]
    for row in data:
        if int(row["component"])==0:ids.append(int(row["node"]))
    if len(ids)!=len(points) or set(ids)!=set(range(1,len(points)+1)) or [
        (int(x["node"]),int(x["component"])) for x in data
        ]!=[(i,c) for i in ids for c in range(10)]:
        raise ValueError("native map order not complete node-major layout")
    fixture=_json(source/"fixture.json")
    names,values=phase_rows(prior/"active-window/state_rank0.jsonl",0,1,
        fixture["period_s"],fixture["phases"],_json(source/"native/cardio1d.yaml"),len(points))
    bind_observed_h5(state,ids,names,values[-1])
    order=np.argsort(ids)
    a=state["physical"][order];d=state["solid_displacement"][order]
    q=state["reduced"]
    F=sorted(chart.fluid_ids);S=sorted(chart.solid_ids)
    # Avoid reading inactive history slots as independent physical states.
    uf=np.zeros((len(points),3));vs=np.zeros_like(uf)
    dm=np.zeros_like(uf);ds=np.zeros_like(uf)
    uf[F]=a[F,:3];vs[S]=a[S,7:10];dm[F]=a[F,4:7];ds[S]=d[S]
    v=gather_aliases(len(chart.velocity_keys),((chart.fu,uf),(chart.sv,vs)))
    g=gather_aliases(len(chart.geometry_keys),((chart.md,dm),(chart.sd,ds)))
    if not np.array_equal(v,q[native["velocity_rows"]]):
        raise ValueError("accepted velocity and native independent rows differ")
    rows=native["geometry_newton_rows"];keep=rows>=0
    if not np.array_equal(g[keep],q[rows[keep]]) or not np.array_equal(a[F,3],q[native["pressure_rows"]]):
        raise ValueError("accepted interior ALE or pressure differs from native rows")
    return chart,native,a,d,evidence


def observe(prior):
    chart,native,a,d,evidence=source_chart(prior)
    c=chart.constraints(a,d);v,g=c["velocity"],c["geometry"]
    if min(v.basis.shape[1],g.basis.shape[1])<1:
        raise ValueError("empty diagnostic kinematic chart")
    xf,xs,_,_,_=chart.coordinates(a,d)
    # Audit raw affine directions separately from their strict chart projections.
    # Retain both vectors and do not certify a raw direction that fails.
    directions={};raw_directions=[];projected_directions=[]
    for name,coeff in (("rotation",(1,0,0)),("stretch",(0,1,0)),("shear",(0,0,1))):
        r,e,s=coeff
        def field(p):return np.column_stack((np.zeros(len(p)),e*p[:,1]+(s-r)*p[:,2],(s+r)*p[:,1]-e*p[:,2]))
        u=np.zeros((len(xf),3));w=np.zeros_like(u)
        F=sorted(chart.fluid_ids);S=sorted(chart.solid_ids)
        u[F]=field(xf[F]);w[S]=field(xs[S])
        # Both source traces coincide to machine precision; use exactly
        # the same velocity alias at the shared nodes.
        I=sorted(chart.shared);w[I]=u[I]
        z=gather_aliases(len(chart.velocity_keys),((chart.fu,u),(chart.sv,w)))
        raw,projected,directions[name]=v.audit_direction(z)
        raw_directions.append(raw);projected_directions.append(projected)
    raw_directions=np.column_stack(raw_directions)
    projected_directions=np.column_stack(projected_directions)
    singular=np.linalg.svd(projected_directions,compute_uv=False)
    projected_rank=int(np.count_nonzero(singular>1e-10*singular[0]))
    if projected_rank!=len(directions):
        raise ValueError("projected reviewed velocity directions are rank deficient")
    # Deterministic nonzero projection of a probe vector, independent of
    # arbitrary rotations within a degenerate SVD nullspace.
    z=g.project(np.cos(np.arange(len(chart.geometry_keys))*.37+1.))
    if np.linalg.norm(z)<=1e-10:raise ValueError("empty geometry probe")
    z/=np.linalg.norm(z)
    p=chart.geometry_probe(a,d,z,GEOMETRY_EPS)
    ph=chart.geometry_probe(a,d,z,GEOMETRY_EPS/2)
    return ({"schema":SCHEMA,"version":1,
        "source_receipt_sha256":digest(Path(prior)/"axial-audit.json"),
        "source_generation_files":evidence["generation_files"],
        "source_diagnostic_files":evidence["diagnostic_files"],
        "joined_nodes":len(chart.points),"fluid_cells":len(chart.fluid),"solid_cells":len(chart.solid),
        "native_newton_rows":native["native_rows"],"pressure_rows_frozen":len(native["pressure_rows"]),
        "velocity":v.report(),"geometry":g.report(),"reviewed_velocity_directions":directions,
        "projected_velocity_direction_rank":projected_rank,
        "all_raw_velocity_directions_strict":all(x["raw_strict_chart_member"] for x in directions.values()),
        "fluid_volume_m3":c["fluid_volume_m3"],"geometry_probe":p,"half_geometry_probe":ph,
        "native_checkpoint_modified":False,"full_dae_state_qualified":False,
        "scope":"exact native first-window alias layout; independent kinematic velocity/geometry increments, not equilibrium or periodic map"},
        {"velocity_keys":np.array(chart.velocity_keys,dtype=str),
         "geometry_keys":np.array(chart.geometry_keys,dtype=str),
         "velocity_rows":native["velocity_rows"],
         "geometry_newton_rows":native["geometry_newton_rows"],
         "pressure_rows":native["pressure_rows"],"fluid_velocity_scatter":chart.fu,
         "solid_velocity_scatter":chart.sv,"mesh_displacement_scatter":chart.md,
         "solid_displacement_scatter":chart.sd,
         "velocity_constraints":v.matrix,"velocity_basis":v.basis,
         "reviewed_velocity_raw_directions":raw_directions,
         "reviewed_velocity_projected_directions":projected_directions,
         "geometry_constraints":g.matrix,"geometry_basis":g.basis,
         "geometry_probe_direction":z})


def publish(prior,dest):
    prior,dest=Path(prior).resolve(),Path(dest).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(prior):
        raise ValueError("new chart destination outside retained source required")
    before=_inventory(prior)
    report,arrays=observe(prior)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".state-chart-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"chart";stage.mkdir()
        np.savez_compressed(stage/"chart.npz",**arrays)
        dump_json(stage/"report.json",report)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,
            "files":_inventory(stage),"source_receipt_sha256":report["source_receipt_sha256"]})
        if _inventory(prior)!=before:raise ValueError("source changed during chart preparation")
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return {**report,"chart_manifest_sha256":digest(dest/"manifest.json")}


def verify_chart(prior,package,expected_sha=None):
    """Verify exact bytes, then independently reconstruct the source subspace."""
    package=Path(package)
    if package.is_symlink() or {p.name for p in package.iterdir()}!={"chart.npz","report.json","manifest.json"}:
        raise ValueError("invalid chart evidence tree")
    before=_inventory(package);sha=before["manifest.json"]
    if expected_sha is not None and sha!=expected_sha:
        raise ValueError("external chart manifest hash mismatch")
    m=_json(package/"manifest.json")
    if (set(m)!={"schema","version","files","source_receipt_sha256"} or m["schema"]!=SCHEMA
        or m["version"]!=1 or m["files"]!={k:v for k,v in before.items() if k!="manifest.json"}):
        raise ValueError("chart byte inventory mismatch")
    report,arrays=observe(prior)
    old=_json(package/"report.json")
    for key in ("schema","version","source_receipt_sha256","source_generation_files",
                "source_diagnostic_files","joined_nodes","fluid_cells","solid_cells",
                "native_newton_rows","pressure_rows_frozen","native_checkpoint_modified",
                "full_dae_state_qualified"):
        if old.get(key)!=report[key]:raise ValueError("chart source/report identity mismatch")
    if m["source_receipt_sha256"]!=report["source_receipt_sha256"]:
        raise ValueError("chart receipt binding mismatch")
    with np.load(package/"chart.npz",allow_pickle=False) as z:
        if len(z.files)!=len(arrays) or set(z.files)!=set(arrays):
            raise ValueError("incomplete chart array set")
        for key,want in arrays.items():
            got=z[key]
            if got.shape!=want.shape or got.dtype.kind!=want.dtype.kind:
                raise ValueError("chart array shape/type mismatch: "+key)
            if key.endswith("_basis"):
                if not np.isfinite(got).all() or np.linalg.norm(got.T@got-np.eye(got.shape[1]))>1e-10:
                    raise ValueError("stored chart basis not orthonormal")
                # Bases can rotate within a degenerate nullspace. Compare
                # subspaces by projection, not individual basis signs.
                if np.linalg.norm(got-want@(want.T@got))>1e-10:
                    raise ValueError("stored chart basis differs from verified subspace")
            elif got.dtype.kind=="f":
                if not np.allclose(got,want,rtol=1e-11,atol=1e-12):
                    raise ValueError("chart operand mismatch: "+key)
            elif not np.array_equal(got,want):
                raise ValueError("chart integer/semantic map mismatch: "+key)
    if _inventory(package)!=before:raise ValueError("chart changed during replay")
    # Only recomputed diagnostics are returned, never trust old floating
    # report fields as independently validated observations.
    return {**report,"chart_manifest_sha256":sha,"externally_anchored":expected_sha is not None,
            "independent_chart_replay_passed":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("prepare");s.add_argument("prior",type=Path);s.add_argument("destination",type=Path)
    s=sub.add_parser("verify");s.add_argument("prior",type=Path);s.add_argument("destination",type=Path)
    s.add_argument("--expected-sha256")
    a=p.parse_args();out=publish(a.prior,a.destination) if a.cmd=="prepare" else verify_chart(a.prior,a.destination,a.expected_sha256)
    print(json.dumps(out,indent=2,allow_nan=False))
