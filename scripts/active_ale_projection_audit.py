"""Offline retained-state ALE extension and finite-volume projection audit."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from active_state_chart_audit import source_chart
from active_evidence_review import _inventory,_json
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.exchange.ale_kinematic_projection import (
    accepted_coordinates,laplace_extension,finite_volume_pair,recover_velocity)

SCHEMA="eonmedimage.retained-ale-kinematic-projection"
AMPLITUDE=1e-5
TOLERANCE=5e-13


def observe(prior):
    prior=Path(prior)
    chart,native,a,d,evidence=source_chart(prior)
    cfg=_json(prior/"active-evidence/ale/case.yaml")["fsi"]
    # This pinned synthetic configuration uses absolute reference Laplace
    # smoothing, not optional updated-geometry elastic mesh stiffness.
    if cfg.get("mesh_elasticity_poisson") is not None:
        raise ValueError("reference Laplace observer does not support incremental mesh elasticity")
    rho_f=cfg["density"];rho_s=cfg["solid_density"]
    ext=laplace_extension(chart)
    # Use a deterministic solid-history probe and project onto the
    # volume tangent *after* harmonic interior extension.
    direction=np.cos(np.arange(len(ext.wall))*.37+.4)
    v,g=accepted_coordinates(chart,a,d)
    results={};arrays={"solid_history_direction":direction,
        "laplace_matrix":ext.K,"extension":ext.E,"interior":ext.interior,
        "wall":ext.wall}
    for label,eps in (("full",AMPLITUDE),("half",AMPLITUDE/2)):
        report,pairs=finite_volume_pair(chart,a,d,ext,direction,eps,
                                       relative_tolerance=TOLERANCE)
        recovery={}
        for arm,(na,nd,q) in pairs.items():
            prefix=label+"_"+arm
            arrays[prefix+"_geometry_increment"]=q
            arrays[prefix+"_physical_before_velocity_repair"]=na
            arrays[prefix+"_solid_displacement"]=nd
            try:
                repaired,recovered=recover_velocity(chart,a,d,na,nd,rho_f,rho_s)
            except ValueError as exc:
                # An incompatible constraint target is evidence, not a
                # license to discard the target or silently relax it.
                if str(exc) not in ("incompatible velocity constraints","incompatible zero constraint row"):
                    raise
                recovery[arm]={"state":"INCOMPATIBLE_KINEMATIC_TARGET","reason":str(exc)}
                continue
            arrays[prefix+"_physical_after_velocity_repair"]=repaired
            recovery[arm]={"state":"KINEMATIC_CORRECTION_COMPUTED",**recovered}
        results[label]={**report,"velocity_recovery":recovery}
    return ({"schema":SCHEMA,"version":1,
            "source_receipt_sha256":digest(prior/"axial-audit.json"),
            "source_generation_files":evidence["generation_files"],
            "native_rows":native["native_rows"],"joined_nodes":len(chart.points),
            "mesh_law":"reference_laplace_absolute",
            "amplitude_m":AMPLITUDE,"relative_volume_tolerance":TOLERANCE,
            "results":results,
            "native_checkpoint_modified":False,"native_equilibrium_verified":False,
            "full_dae_state_qualified":False,
            "scope":"detached offline geometry and velocity candidates only; no pressure/momentum solve or native restart"},arrays)


def publish(prior,dest):
    prior,dest=Path(prior).resolve(),Path(dest).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(prior):
        raise ValueError("new detached destination required")
    before=_inventory(prior)
    report,arrays=observe(prior)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ale-projection-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"projection";stage.mkdir()
        np.savez_compressed(stage/"operands.npz",**arrays)
        dump_json(stage/"report.json",report)
        dump_json(stage/"manifest.json",{"schema":SCHEMA,"version":1,
            "source_receipt_sha256":report["source_receipt_sha256"],"files":_inventory(stage)})
        if _inventory(prior)!=before:raise ValueError("retained source changed during projection")
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return {**report,"projection_manifest_sha256":digest(dest/"manifest.json")}


def verify(prior,package,expected_sha=None):
    package=Path(package)
    if package.is_symlink() or {p.name for p in package.iterdir()}!={"operands.npz","report.json","manifest.json"}:
        raise ValueError("invalid projection package")
    before=_inventory(package);sha=before["manifest.json"]
    m=_json(package/"manifest.json")
    if (expected_sha is not None and sha!=expected_sha or set(m)!={"schema","version","source_receipt_sha256","files"}
        or m["schema"]!=SCHEMA or m["version"]!=1
        or m["files"]!={k:v for k,v in before.items() if k!="manifest.json"}):
        raise ValueError("projection manifest or inventory mismatch")
    actual,arrays=observe(prior)
    old=_json(package/"report.json")
    for key in ("schema","version","source_receipt_sha256","source_generation_files",
                "native_rows","joined_nodes","mesh_law","amplitude_m",
                "relative_volume_tolerance","native_checkpoint_modified",
                "native_equilibrium_verified","full_dae_state_qualified"):
        if old.get(key)!=actual[key]:raise ValueError("projection report identity mismatch")
    if m["source_receipt_sha256"]!=actual["source_receipt_sha256"]:
        raise ValueError("projection source binding mismatch")
    with np.load(package/"operands.npz",allow_pickle=False) as z:
        if len(z.files)!=len(arrays) or set(z.files)!=set(arrays):raise ValueError("projection operand set mismatch")
        for key,want in arrays.items():
            got=z[key]
            if got.shape!=want.shape or got.dtype.kind!=want.dtype.kind:
                raise ValueError("projection operand shape/type mismatch")
            if got.dtype.kind=="f":
                if not np.allclose(got,want,rtol=1e-10,atol=1e-14):
                    raise ValueError("projection operand mismatch: "+key)
            elif not np.array_equal(got,want):
                raise ValueError("projection integer map mismatch")
    if _inventory(package)!=before:raise ValueError("projection changed during replay")
    return {**actual,"projection_manifest_sha256":sha,
            "externally_anchored":expected_sha is not None,"independent_replay_passed":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("prepare");a.add_argument("prior",type=Path);a.add_argument("destination",type=Path)
    a=s.add_parser("verify");a.add_argument("prior",type=Path);a.add_argument("destination",type=Path)
    a.add_argument("--expected-sha256")
    args=p.parse_args()
    print(json.dumps(publish(args.prior,args.destination) if args.cmd=="prepare" else
                     verify(args.prior,args.destination,args.expected_sha256),
                     indent=2,allow_nan=False))
