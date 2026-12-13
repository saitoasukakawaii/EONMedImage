"""Independent P1 Cauchy traction and matching ALE trace observations.

The archived native phase state is sufficient for these continuum
diagnostics, not for the assembled weak-form interface residual, native
Jacobian, or a discrete angular-momentum conservation certificate.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from active_cycle_audit import load_states
from active_evidence_review import verify
from active_torsion_audit import joined_reference, rigid_projection
from eonmedimage.exchange.bundle import digest


def finite(a, shape, name):
    a = np.asarray(a, float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("invalid " + name)
    return a


def conn(a, width, n):
    a = np.asarray(a)
    if (a.ndim != 2 or a.shape[1] != width or not len(a)
            or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n
            or any(len(set(row)) != width for row in a)
            or len({tuple(sorted(row)) for row in a}) != len(a)):
        raise ValueError("invalid mesh connectivity")
    return a


def boundary_owners(tets, faces, n):
    """Find exactly one adjacent fluid tetrahedron for each interface face."""
    tets, faces = conn(tets, 4, n), conn(faces, 3, n)
    owners = {}
    for k, cell in enumerate(tets):
        for face in combinations(cell.tolist(), 3):
            owners.setdefault(tuple(sorted(face)), []).append(k)
    result = []
    for face in faces:
        found = owners.get(tuple(sorted(face)), [])
        if len(found) != 1:
            raise ValueError("interface face must have exactly one fluid owner")
        k = found[0]
        local = [int(np.flatnonzero(tets[k] == i)[0]) for i in face]
        result.append((k, local))
    return result


def volume_ratios(reference, current, tets):
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    if ref.ndim != 2 or ref.shape[1] != 3:
        raise ValueError("invalid reference coordinates")
    ref = finite(ref, ref.shape, "reference coordinates")
    cur = finite(cur, ref.shape, "current coordinates")
    tets = conn(tets, 4, len(ref))
    a, b = ref[tets], cur[tets]
    d0 = a[:, 1:] - a[:, :1]
    d1 = b[:, 1:] - b[:, :1]
    scale = np.max(np.linalg.norm(d0, axis=2), axis=1)
    if np.any(scale <= 0):
        raise ValueError("degenerate reference cell")
    r = np.linalg.det(d0/scale[:, None, None])
    if np.any(abs(r) <= 1e-12):
        raise ValueError("degenerate reference cell")
    ratio = np.linalg.det(d1/scale[:, None, None])/r
    if not np.isfinite(ratio).all() or np.any(ratio <= 0):
        raise ValueError("inverted or degenerate current cell")
    return ratio


def face_load(x, u, p, face, mu, center, direction=None):
    """Fluid-on-solid load for a P1 velocity/pressure tetrahedron face.

    Stress = -p I + mu (grad u + grad u^T). Use the *outward fluid*
    area vector and its opposite reaction on the solid. Consistent P1
    face integration gives exact nodal force, torque and trace power.
    With a supplied (dx,du,dp), return the analytic directional action
    including geometry, gradients, pressure and lever-arm variations.
    """
    x, u, p = finite(x,(4,3),"cell position"), finite(u,(4,3),"velocity"), finite(p,(4,),"pressure")
    center = finite(center,(3,),"moment center")
    f = np.asarray(face)
    if (f.shape != (3,) or f.dtype.kind not in "iu" or f.min()<0
            or f.max()>3 or len(set(f)) != 3 or not np.isfinite(mu) or mu<=0):
        raise ValueError("invalid face or viscosity")
    other = next(i for i in range(4) if i not in f)
    D, U = x[1:]-x[0], u[1:]-u[0]
    scale = np.max(np.linalg.norm(D,axis=1))
    if scale<=0 or abs(np.linalg.det(D/scale))<=1e-12:
        raise ValueError("degenerate current cell")
    G = np.linalg.solve(D,U).T
    a,b,c = x[f]
    A = .5*np.cross(b-a,c-a)
    sign = -1. if A@(x[other]-a)>0 else 1.
    A *= sign
    if np.linalg.norm(A)<=0:
        raise ValueError("degenerate face")
    S = mu*(G+G.T)[None,:,:]-p[f,None,None]*np.eye(3)[None,:,:]
    W = (np.ones((3,3))+np.eye(3))/12
    force = -W@np.einsum("aij,j->ai",S,A)
    lever = x[f]-center
    out = {"force_n":force.sum(axis=0),
           "moment_nm":np.cross(lever,force).sum(axis=0),
           "trace_power_w":float(np.sum(u[f]*force)),
           "area_m2":float(np.linalg.norm(A))}
    if direction is None:
        return out
    dx,du,dp = direction
    dx,du,dp = finite(dx,(4,3),"position direction"),finite(du,(4,3),"velocity direction"),finite(dp,(4,),"pressure direction")
    dD,dU = dx[1:]-dx[0],du[1:]-du[0]
    dG = np.linalg.solve(D,dU-dD@G.T).T
    da,db,dc = dx[f]
    dA = .5*sign*(np.cross(db-da,c-a)+np.cross(b-a,dc-da))
    dS = mu*(dG+dG.T)[None,:,:]-dp[f,None,None]*np.eye(3)[None,:,:]
    df = -W@(np.einsum("aij,j->ai",dS,A)+np.einsum("aij,j->ai",S,dA))
    return out, {"force_n":df.sum(axis=0),
                 "moment_nm":(np.cross(dx[f],force)+np.cross(lever,df)).sum(axis=0),
                 "trace_power_w":float(np.sum(du[f]*force+u[f]*df)),
                 "area_m2":float(A@dA/np.linalg.norm(A))}


def matching_trace(points, mesh_d, solid_d, fluid_u, solid_v):
    """Observe the actual shared-node endpoint displacement/velocity traces."""
    points = np.asarray(points,float)
    if points.ndim != 2 or points.shape[1]!=3 or len(points)<4:
        raise ValueError("matching interface points required")
    shape = points.shape
    mesh_d,solid_d,fluid_u,solid_v = [finite(v,shape,n) for v,n in
        zip((mesh_d,solid_d,fluid_u,solid_v),("ALE d","solid d","fluid u","solid v"))]
    delta_d,delta_v=mesh_d-solid_d,fluid_u-solid_v
    a,b=rigid_projection(points,np.stack((mesh_d,solid_d)))["rotation_rad"]
    return {"max_displacement_jump_m":float(np.linalg.norm(delta_d,axis=1).max()),
            "max_velocity_jump_m_s":float(np.linalg.norm(delta_v,axis=1).max()),
            "mesh_rotation_rad":a.tolist(),"solid_rotation_rad":b.tolist(),
            "rotation_jump_rad":(a-b).tolist()}


def phase_report(ref_f, ref_s, fluid_tets, solid_tets, faces, owners,
                 interface_ids, interface_solid_ids, mesh_d, solid_d,
                 fluid_u, pressure, solid_v, mu, center, axis):
    x=ref_f+mesh_d
    solid=ref_s+solid_d
    vf,vs=volume_ratios(ref_f,x,fluid_tets),volume_ratios(ref_s,solid,solid_tets)
    trace=matching_trace(ref_f[interface_ids],mesh_d[interface_ids],
                         solid_d[interface_solid_ids],fluid_u[interface_ids],
                         solid_v[interface_solid_ids])
    force,moment,dforce,dmoment=[np.zeros(3) for _ in range(4)]
    power,area,dpower,darea=0.,0.,0.,0.
    e=np.eye(3)[axis]
    for k,local in owners:
        ids=fluid_tets[k]
        xx,uu,pp=x[ids],fluid_u[ids],pressure[ids]
        # Objective rigid rotation of the current geometry and velocity.
        # This is not a perturbation of the native reduced unknown vector.
        out,action=face_load(xx,uu,pp,local,mu,center,
                             (np.cross(e,xx-center),np.cross(e,uu),np.zeros(4)))
        force+=out["force_n"];moment+=out["moment_nm"]
        power+=out["trace_power_w"];area+=out["area_m2"]
        dforce+=action["force_n"];dmoment+=action["moment_nm"]
        dpower+=action["trace_power_w"];darea+=action["area_m2"]
    return {**trace,"min_fluid_j":float(vf.min()),"min_solid_j":float(vs.min()),
            "fluid_on_solid_force_n":force.tolist(),
            "fluid_on_solid_moment_nm":moment.tolist(),
            "axial_fluid_on_solid_moment_nm":float(moment[axis]),
            "fluid_on_solid_trace_power_w":power,"interface_area_m2":area,
            "rotation_action_force_covariance_error_n":float(np.linalg.norm(dforce-np.cross(e,force))),
            "rotation_action_moment_covariance_error_nm":float(np.linalg.norm(dmoment-np.cross(e,moment))),
            "rotation_action_power_error_w":abs(dpower),
            "rotation_action_area_error_m2":abs(darea)}


def audit_archive(archive, expected_hash=None):
    """Replay the existing audit first, then inspect exact accepted phase states."""
    archive=Path(archive)
    evidence=verify(archive,expected_manifest_sha256=expected_hash)
    root,results=archive/"inputs",archive/"results"
    import meshio
    fixture=json.loads((root/"fixture.json").read_text(encoding="utf-8"))
    spec=json.loads((root/"ale/reviewed-spec.json").read_text(encoding="utf-8"))
    support=fixture.get("circumferential_support")
    if support is not None and (support.get("reviewed") is not True or
                                support.get("axis")!=0 or support.get("tag")!=14):
        raise ValueError("only the reviewed axial synthetic fixture is supported")
    if any(p["axis"]!=0 for p in spec["ports"]):
        raise ValueError("only Cartesian x-axis full caps supported")
    center=finite(support["center_lps_m"] if support else [0.,0.,0.],(3,),"axis center")
    mf,ms=meshio.read(root/"ale/fluid.msh"),meshio.read(root/"ale/solid.msh")
    ref_f,ref_s=mf.points,ms.points
    ft,st=mf.get_cells_type("tetra"),ms.get_cells_type("tetra")
    faces=mf.get_cells_type("triangle")[mf.get_cell_data("gmsh:physical","triangle")==3]
    sf=ms.get_cells_type("triangle")[ms.get_cell_data("gmsh:physical","triangle")==13]
    joined,solid_ids=joined_reference(root)
    fi=np.unique(faces)
    si_lookup={int(solid_ids[i]):int(i) for i in np.unique(sf)}
    if set(si_lookup)!=set(map(int,fi)):
        raise ValueError("non-bijective matching interface")
    si=np.array([si_lookup[int(i)] for i in fi],int)
    if not np.array_equal(ref_f[fi],ref_s[si]):
        raise ValueError("reference interface coordinates differ")
    # Verify matching interface face connectivity independently of orientation.
    if {tuple(sorted(f)) for f in faces}!={tuple(sorted(solid_ids[f])) for f in sf}:
        raise ValueError("nonmatching interface face topology")
    owners=boundary_owners(ft,faces,len(ref_f))
    actual=evidence["accepted_complete_cycles"]
    fixture={**fixture,"cycles":actual}
    native=json.loads((root/"native/cardio1d.yaml").read_text(encoding="utf-8"))
    raw,names,_=load_states(results,fixture,native,len(joined))
    index={n:i for i,n in enumerate(names)}
    def field(ids,kind,components):
        cols=[index[f"3d.node.{int(i)+1}.{kind}.{c}"] for i in ids for c in components]
        return raw[:,cols].reshape(len(raw),len(ids),len(components))
    fluid_ids=np.arange(len(ref_f))
    u=field(fluid_ids,"physical",range(3))
    p=field(fluid_ids,"physical",[3])[:,:,0]
    dm=field(fluid_ids,"physical",range(4,7))
    ds=field(solid_ids,"solid_d",range(3))
    v=field(solid_ids,"physical",range(7,10))
    rows=[]
    for k in range(len(raw)):
        report=phase_report(ref_f,ref_s,ft,st,faces,owners,fi,si,dm[k],ds[k],u[k],p[k],v[k],
                            spec["physics"]["viscosity"],center,0)
        rows.append({"phase_index":k+1,"time_s":fixture["period_s"]*((k+1)/fixture["phases"]),**report})
    # Bind all bytes before and after the observations. Existing verification
    # is not a signature; externally retain the manifest digest if required.
    if digest(archive/"manifest.json")!=evidence["manifest_sha256"]:
        raise ValueError("archive manifest changed during observation")
    # Verify file bytes again without re-running the previous audits.
    from active_evidence_review import _payload, _json
    if _payload(archive)!=_json(archive/"manifest.json")["files"]:
        raise ValueError("archive payload changed during observation")
    maxima={key:max(r[key] for r in rows) for key in (
        "max_displacement_jump_m","max_velocity_jump_m_s",
        "rotation_action_force_covariance_error_n","rotation_action_moment_covariance_error_nm",
        "rotation_action_power_error_w","rotation_action_area_error_m2")}
    return {"schema":"eonmedimage.native-interface-observation","version":1,
            "archive_manifest_sha256":evidence["manifest_sha256"],
            "raw_replay_verified":True,"externally_anchored":evidence["externally_anchored"],
            "full_state_periodic_converged":evidence["full_state_periodic_converged"],
            "interface_nodes":len(fi),"interface_faces":len(faces),
            "moment_center_lps_m":center.tolist(),"axis":0,
            "summary":{**maxima,"min_fluid_j":min(r["min_fluid_j"] for r in rows),
                       "min_solid_j":min(r["min_solid_j"] for r in rows),
                       "peak_abs_axial_fluid_on_solid_moment_nm":max(abs(r["axial_fluid_on_solid_moment_nm"]) for r in rows)},
            "discrete_interface_balance_verified":False,"native_coupled_jacobian_verified":False,
            "scope":"P1 continuum Cauchy traction, shared endpoint traces and reference rotation derivative; no discrete residual conservation or native tangent claim",
            "phases":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--expected-manifest-sha256")
    args=parser.parse_args()
    print(json.dumps(audit_archive(args.archive,args.expected_manifest_sha256),indent=2,allow_nan=False))
