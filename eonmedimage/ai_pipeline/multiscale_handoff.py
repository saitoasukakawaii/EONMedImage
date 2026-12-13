"""Shared reviewed lumen to 0D/1D neutral network and 3D CFD geometry."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from ..exchange.bundle import dump_json,digest,check_bundle
from ..exchange.cardio_network import tree_from_paths,network_si,native_0d_resistive
from ..vascular.paths import image_paths
from .anatomy import _load_reviewed,aorta_candidate,prepare_reviewed_cfd

def prepare_multiscale(evidence,mapping,geometry,destination,*,source_lps,targets,outlet_tags,
                       density_kg_m3,viscosity_pa_s,wall_default,tree_reviewed,native_0d=None,connections=()):
    """Explicit tree semantics. Never collapse dissection loops into a tree."""
    if tree_reviewed is not True or not isinstance(mapping,dict) or any(k in {"true_lumen","false_lumen","flap","wall","thrombus"} or k.startswith("tear:") for k in mapping):
        raise ValueError("explicit reviewed non-dissection tree required")
    if not isinstance(targets,list) or not targets or len(targets)!=len(outlet_tags):
        raise ValueError("explicit matched outlet targets and tags required")
    if len(set(outlet_tags))!=len(outlet_tags): raise ValueError("duplicate outlet tags")
    src,pred,spec,review,gt,source_hash=_load_reviewed(evidence)
    mask=aorta_candidate(src,pred,spec,review,mapping,connections=connections,ground_truth=gt)
    ports=geometry["ports"]
    by_tag={p["tag"]:p for p in ports}
    if len(by_tag)!=len(ports) or set(by_tag)!={1,*outlet_tags} or 1 in outlet_tags:
        raise ValueError("same inlet/outlet tags required for 0D/1D/3D")
    tolerance=float(geometry.get("tolerance_mm",1.))
    if not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError("positive port tolerance required")
    for tag,point in [(1,source_lps),*zip(outlet_tags,targets)]:
        p=np.asarray(point,float); c=np.asarray(by_tag[tag]["center_mm"],float)
        if p.shape!=(3,) or c.shape!=(3,) or not np.isfinite([p,c]).all() or np.linalg.norm(p-c)>tolerance:
            raise ValueError("centerline seed not matched to reviewed 3D port")
    paths=image_paths(mask,source_lps,targets)
    branches=tree_from_paths(paths,outlet_tags)
    net=network_si(branches,density=density_kg_m3,viscosity=viscosity_pa_s,wall={b.id:wall_default for b in branches})
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eon-multi-",dir=dest.parent) as d:
        stage=Path(d)/"handoff"; stage.mkdir()
        prepare_reviewed_cfd(evidence,mapping,geometry,stage/"cfd",connections=connections)
        check_bundle(stage/"cfd"/"case")
        dump_json(stage/"network.si.json",net)
        if native_0d is not None: dump_json(stage/"cardio0d.json",native_0d_resistive(net,**native_0d))
        files={p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        dump_json(stage/"manifest.json",{"schema":"eonmedimage.ai.multiscale.v1","source_manifest_sha256":source_hash,
            "outlet_tags":list(outlet_tags),"files":files,"state":"PREPARED_NOT_COUPLED",
            "scope":"neutral tree and CFD geometry; no native 1D/3D coupling or calibrated RCR"})
        if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
        os.rename(stage,dest)
    return dest

def check_multiscale(evidence,root):
    from .solver_qualification import check_handoff
    root=Path(root)
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")): raise ValueError("unsafe multiscale package")
    r=json.loads((root/"manifest.json").read_text())
    actual={p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob("*")) if p.is_file() and p!=root/"manifest.json"}
    if r.get("schema")!="eonmedimage.ai.multiscale.v1" or r.get("source_manifest_sha256")!=digest(Path(evidence)/"manifest.json") or r["files"]!=actual:
        raise ValueError("multiscale manifest mismatch")
    check_handoff(evidence,root/"cfd")
    check_bundle(root/"cfd"/"case")
    network=json.loads((root/"network.si.json").read_text())
    ports=json.loads((root/"cfd"/"case"/"anatomy.json").read_text())["ports"]
    if {p["tag"] for p in ports}!={1,*r["outlet_tags"]}: raise ValueError("3D port tags differ")
    if network.get("schema")!="eonmedimage.cardio-network" or {b["outlet_tag"] for b in network["branches"] if b["outlet_tag"] is not None}!=set(r["outlet_tags"]):
        raise ValueError("network outlet tags differ")
    return r
