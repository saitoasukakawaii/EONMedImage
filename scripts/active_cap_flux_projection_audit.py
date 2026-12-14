"""Reuse verified retained ALE geometry and audit an alternative flux constraint."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from active_ale_projection_audit import verify
from active_state_chart_audit import source_chart
from active_evidence_review import _inventory, _json
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.exchange.cap_flux_projection import recover_flux_velocity


def run(retained, destination):
    retained=Path(retained).resolve();dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(retained):
        raise ValueError("new destination outside retained evidence required")
    before=_inventory(retained)
    prior=retained/"prior";projection=retained/"projection"
    anchor=_json(retained/"projection-preparation.json")["projection_manifest_sha256"]
    old=verify(prior,projection,anchor)
    chart,native,a,d,evidence=source_chart(prior)
    if old["source_generation_files"]!=evidence["generation_files"]:
        raise ValueError("retained source generation mismatch")
    cfg=_json(prior/"active-evidence/ale/case.yaml")["fsi"]
    results={};arrays={}
    with np.load(projection/"operands.npz",allow_pickle=False) as data:
        for scale in ("full","half"):
            for arm in ("plus","minus"):
                key=scale+"_"+arm
                na=data[key+"_physical_before_velocity_repair"]
                nd=data[key+"_solid_displacement"]
                try:
                    out,rep=recover_flux_velocity(chart,a,d,na,nd,cfg["density"],cfg["solid_density"])
                except ValueError as exc:
                    if str(exc) not in ("incompatible velocity constraints","incompatible zero constraint row"):
                        raise
                    results[key]={"state":"INCOMPATIBLE_FLUX_AND_DIVERGENCE_TARGET","reason":str(exc)}
                    continue
                results[key]={"state":"FLUX_KINEMATIC_CORRECTION_COMPUTED",**rep}
                arrays[key+"_physical"]=out
                arrays[key+"_solid_displacement"]=nd
    if _inventory(retained)!=before:
        raise ValueError("retained input changed")
    report={"schema":"eonmedimage.retained-cap-flux-projection","version":1,
            "previous_projection_manifest_sha256":anchor,
            "source_receipt_sha256":old["source_receipt_sha256"],
            "source_generation_files":evidence["generation_files"],
            "cases":results,"compatible_arms":len(arrays)//2,
            "native_checkpoint_modified":False,"native_dae_qualified":False,
            "source_unchanged":True}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flux-projection-",dir=dest.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        np.savez_compressed(stage/"operands.npz",**arrays)
        dump_json(stage/"report.json",report)
        dump_json(stage/"manifest.json",{"schema":report["schema"],"version":1,
            "previous_projection_manifest_sha256":anchor,"files":_inventory(stage)})
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return {**report,"manifest_sha256":digest(dest/"manifest.json")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("retained",type=Path);p.add_argument("destination",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.retained,a.destination),indent=2,allow_nan=False))
