"""Try strict finite recovery from a joint first-order harmonic wall tangent."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from active_ale_projection_audit import verify
from active_state_chart_audit import source_chart
from active_evidence_review import _inventory, _json
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.ale_kinematic_projection import (
    finite_volume_pair, laplace_extension)
from eonmedimage.exchange.cap_flux_projection import recover_flux_velocity
from eonmedimage.exchange.joint_kinematic_tangent import chart_tangent

SCHEMA = "eonmedimage.retained-joint-kinematic-tangent"
# Keep the old finite recovery tolerances and physical constraints.
AMPLITUDE = 1e-5
GEOMETRY_REJECTIONS = {
    "empty independent volume-tangent probe",
    "finite-volume correction derivative degenerate",
    "finite-volume correction failed within budget",
    "finite-volume correction did not converge",
    "accepted geometry inverted",
    "degenerate tetrahedron",
}
VELOCITY_REJECTIONS = {
    "incompatible velocity constraints",
    "incompatible zero constraint row",
    "ambiguous constraint rank",
    "independent cap integral recovery failed",
    "independent cell divergence recovery failed",
}


def run(retained, destination):
    retained=Path(retained).resolve()
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(retained):
        raise ValueError("new output outside retained source required")
    before=_inventory(retained)
    prior=retained/"prior"
    projection=retained/"projection"
    anchor=_json(retained/"projection-preparation.json")["projection_manifest_sha256"]
    old=verify(prior,projection,anchor)
    chart,_,a,d,evidence=source_chart(prior)
    if old["source_generation_files"]!=evidence["generation_files"]:
        raise ValueError("retained source generation mismatch")
    cfg=_json(prior/"active-evidence/ale/case.yaml")["fsi"]
    if cfg.get("mesh_elasticity_poisson") is not None:
        raise ValueError("only reference absolute Laplace law reviewed")
    ext=laplace_extension(chart)
    with np.load(projection/"operands.npz",allow_pickle=False) as data:
        raw=data["solid_history_direction"].copy()
    arrays={}
    results={}
    tangent_report,pair=chart_tangent(chart,a,d,ext,raw)
    if pair is not None:
        wall,dv=pair
        arrays["wall_tangent"]=wall
        arrays["velocity_derivative_s_inv"]=dv
        # First-order compatibility is not sufficient at finite amplitude.
        # Try the old volume repair and the old cap/divergence solve; never
        # publish a rejected arm as a recovered physical state.
        x0=chart.coordinates(a,d)[0][sorted(chart.fluid_ids)]
        for scale,eps in (("full",AMPLITUDE),("half",AMPLITUDE/2)):
            try:
                vreport,arms=finite_volume_pair(chart,a,d,ext,wall,eps)
            except ValueError as exc:
                if str(exc) not in GEOMETRY_REJECTIONS:
                    raise
                for sign in ("plus","minus"):
                    results[scale+"_"+sign]={"state":"REJECTED_FINITE_GEOMETRY","reason":str(exc)}
                continue
            for sign,(na,nd,q) in arms.items():
                key=scale+"_"+sign
                x1=chart.coordinates(na,nd)[0][sorted(chart.fluid_ids)]
                # Exclude a zero fluid update or a pure translation.
                change=x1-x0
                centered=change-change.mean(axis=0)
                shape_norm=float(np.linalg.norm(centered))
                if shape_norm<=1e-8*eps:
                    results[key]={"state":"REJECTED_NO_FLUID_SHAPE_CHANGE",
                                  "centered_fluid_displacement_l2_m":shape_norm}
                    continue
                try:
                    recovered,repair=recover_flux_velocity(chart,a,d,na,nd,
                                                            cfg["density"],cfg["solid_density"])
                except ValueError as exc:
                    if str(exc) not in VELOCITY_REJECTIONS:
                        raise
                    results[key]={"state":"REJECTED_FINITE_VELOCITY","reason":str(exc),
                                  "volume":vreport["pairs"][sign]}
                    continue
                results[key]={"state":"DETACHED_FINITE_KINEMATIC_CANDIDATE",
                              "volume":vreport["pairs"][sign],"repair":repair,
                              "centered_fluid_displacement_l2_m":shape_norm}
                arrays[key+"_physical"]=recovered
                arrays[key+"_solid_displacement"]=nd
                arrays[key+"_geometry_increment"]=q
    else:
        for scale in ("full","half"):
            for sign in ("plus","minus"):
                results[scale+"_"+sign]={"state":tangent_report["state"],
                                        "finite_recovery_attempted":False}
    if _inventory(retained)!=before:
        raise ValueError("retained evidence changed")
    report={"schema":SCHEMA,"version":1,
            "projection_manifest_sha256":anchor,
            "source_generation_files":evidence["generation_files"],
            "linear_tangent":tangent_report,"cases":results,
            "finite_compatible_arms":sum(x["state"]=="DETACHED_FINITE_KINEMATIC_CANDIDATE"
                                         for x in results.values()),
            "source_unchanged":True,"native_checkpoint_modified":False,
            "native_dae_qualified":False,
            "scope":"strict detached kinematic screening, not nonlinear coupled DAE recovery"}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".joint-tangent-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        np.savez_compressed(stage/"operands.npz",**arrays)
        dump_json(stage/"report.json",report)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,"files":_inventory(stage)})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return {**report,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("retained",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.retained,args.destination),indent=2,allow_nan=False))
