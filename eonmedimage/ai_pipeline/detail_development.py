"""Freeze image-only candidate regions, then prepare native/fine development data.

No held-out cases, reference-driven ROI expansion, discarded negatives,
automatic annotation approval, or claim of recovered subvoxel anatomy.
"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume,write_volume
from ..preprocessing import crop,resample_to
from .cascade import _grid
from .contracts import fingerprint,aligned
from .dataset import load_manifest
from .evidence import check_evidence
from .native_pair import archive_pair
from .partial_data import development,load_case,LABELS
from .thin_instances import plan_detail_rois

SCHEMA="eonmedimage.ai.detail-development.v1"
CODE=("detail_development.py","partial_data.py","thin_instances.py","cascade.py",
      "contracts.py","dataset.py","evidence.py")


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _code():
    return {k:digest(Path(__file__).parent/k) for k in CODE}


def _ids(values,allowed):
    return (isinstance(values,list) and bool(values) and all(type(k) is int and k in allowed for k in values)
            and len(set(values))==len(values))


def _freeze(spec):
    spec=Path(spec).absolute()
    spec_sha=digest(spec)
    d=_read(spec)
    fields={"schema","dataset","declaration","candidates","candidate_ids","target_ids",
            "roi","spacing_mm","min_observed_coverage","max_total_output_voxels"}
    if (set(d)!=fields or d["schema"]!=SCHEMA or not _ids(d["candidate_ids"],range(1,7))
            or not _ids(d["target_ids"],(3,4))
            or type(d["min_observed_coverage"]) not in (int,float) or not 0<d["min_observed_coverage"]<=1
            or type(d["max_total_output_voxels"]) is not int or d["max_total_output_voxels"]<1
            or not isinstance(d["roi"],dict)
            or set(d["roi"])!={"margin_mm","max_voxels","max_instances","max_roi_voxels","max_total_roi_voxels"}):
        raise ValueError("explicit thin-structure detail policy required")
    spacing=d["spacing_mm"]
    if (spacing is not None and (not isinstance(spacing,list) or len(spacing)!=3
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in spacing))):
        raise ValueError("positive explicit fine spacing required")
    for key in ("dataset","declaration"):
        if not isinstance(d[key],str) or not Path(d[key]).is_absolute():
            raise ValueError("absolute source manifest and declaration paths required")
    dataset_sha,declaration_sha=digest(d["dataset"]),digest(d["declaration"])
    cases=load_manifest(d["dataset"],verify=False)
    if {c.split for c in cases}!={"train","validation"} or set(d["candidates"])!={c.id for c in cases}:
        raise ValueError("exact development-only candidate cases required")
    rows=[]
    for c in cases:
        entry=d["candidates"][c.id]
        if (set(entry)!={"evidence","evidence_sha256","source"}
                or entry["source"]!="image_only_prediction"
                or not Path(entry["evidence"]).is_absolute()):
            raise ValueError("explicit image-only candidate provenance required")
        pack=Path(entry["evidence"])
        if (pack.is_symlink() or (pack/"ground_truth.npz").exists() or (pack/"ground_truth.npz").is_symlink()
                or (pack/"review.json").exists() or (pack/"review.json").is_symlink()
                or digest(pack/"manifest.json")!=entry["evidence_sha256"]):
            raise ValueError("candidate must be an original reference-free prediction")
        report=check_evidence(pack)
        run=_read(pack/"run.json")
        if (run.get("parent_evidence_sha256") is not None or report["ground_truth_sha256"] is not None
                or not set(d["candidate_ids"])<=set(run["model"]["labels"])):
            raise ValueError("candidate provenance or vocabulary differs")
        if digest(c.image)!=c.image_sha256:
            raise ValueError("source image identity differs")
        image=read_volume(c.image)
        if report["input_sha256"]!=fingerprint(image):
            raise ValueError("candidate not tied to source image")
        pred=aligned(image,read_volume(pack/"prediction.npz","label"))
        if fingerprint(pred)!=report["prediction_sha256"] or digest(pack/"manifest.json")!=entry["evidence_sha256"]:
            raise ValueError("candidate changed during ROI planning")
        if spacing is not None and any(a>b+1e-8 for a,b in zip(spacing,image.spatial.spacing)):
            raise ValueError("detail resampling must not coarsen a native axis")
        candidate=image.with_data(np.isin(pred.data,d["candidate_ids"]),"mask")
        plan=plan_detail_rois(candidate,**d["roi"])
        rows.append({"case":c.id,"group":c.group,"split":c.split,"image_sha256":c.image_sha256,
                     "candidate_evidence_sha256":entry["evidence_sha256"],"plan":plan,
                     "state":"ROI_FROZEN" if plan["regions"] else "NO_CANDIDATE"})
    if digest(spec)!=spec_sha or digest(d["dataset"])!=dataset_sha or digest(d["declaration"])!=declaration_sha:
        raise ValueError("source inputs changed during planning")
    return {"schema":SCHEMA+".plan","spec":str(spec),"spec_sha256":spec_sha,
            "dataset_sha256":dataset_sha,"declaration_sha256":declaration_sha,
            "policy":d,"cases":rows,"code_sha256":_code(),
            "scope":"candidate-derived regions only; no source reference volumes opened"}


def freeze(spec,output):
    plan=_freeze(spec)
    sha=archive_pair(output,plan)
    return {"plan_sha256":sha,"cases":len(plan["cases"]),
            "empty_candidates":sum(r["state"]=="NO_CANDIDATE" for r in plan["cases"]),
            "state":"ROI_PLAN_FROZEN"}


def _plan(path,sha):
    if digest(path)!=sha:
        raise ValueError("detail plan identity differs")
    p=_read(path)
    if p!=_freeze(p["spec"]):
        raise ValueError("frozen candidate plan or source changed")
    return p


def _local_states(states,labels):
    present=set(map(int,np.unique(labels.data)))
    result={}
    for name,k in LABELS.items():
        state=states[name]
        if state in ("present","absent"):
            result[name]="present" if k in present else "absent"
        else:
            result[name]="partial" if k in present else "unknown"
    return result


def prepare(plan_path,sha,destination):
    plan=_plan(plan_path,sha)
    d=plan["policy"]
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    # Only after the immutable image-only ROI plan is confirmed are
    # source reference volumes read.
    cases,_,_=development(d["dataset"],d["declaration"],d["roi"]["max_voxels"])
    decl=_read(d["declaration"])["cases"]
    frozen={r["case"]:r for r in plan["cases"]}
    reports,blockers=[],[]
    total=0
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".detail-data-",dir=root.parent) as tmp:
        stage=Path(tmp)/"out"
        stage.mkdir()
        data=stage/"volumes"
        data.mkdir()
        rows=[]; declarations={}
        for case in cases:
            image,ref=load_case(case)
            r=frozen[case.id]
            regions=r["plan"]["regions"]
            union=np.zeros(image.shape,bool)
            for region in regions:
                union[tuple(slice(a,b) for a,b in zip(region["start_xyz"],region["stop_xyz"]))]=True
            coverage={}
            for k in d["target_ids"]:
                n=int(np.count_nonzero(ref.data==k))
                coverage[str(k)]=float(np.count_nonzero((ref.data==k)&union)/n) if n else None
                if n and coverage[str(k)]<d["min_observed_coverage"]:
                    blockers.append({"case":case.id,"state":"OBSERVED_TARGET_OUTSIDE_FROZEN_ROIS","label":k})
            if not regions:
                blockers.append({"case":case.id,"state":"NO_CANDIDATE"})
            report={"case":case.id,"observed_target_coverage":coverage,"regions":[]}
            for region in regions:
                native=crop(image,region["start_xyz"],region["stop_xyz"])
                target=crop(ref,region["start_xyz"],region["stop_xyz"])
                fine=native if d["spacing_mm"] is None else _grid(native,d["spacing_mm"],d["roi"]["max_roi_voxels"])
                labels=target if fine is native else resample_to(target,fine.spatial,fine.shape,order=0,
                            max_voxels=d["roi"]["max_roi_voxels"])
                labels=aligned(fine,labels)
                total+=math.prod(fine.shape)
                cid=f"ROI_{len(rows)+1:08d}"
                states=_local_states(decl[case.id]["states"],labels)
                item={"region":region,"shape_xyz":list(fine.shape),"image_sha256":fingerprint(fine),
                      "reference_sha256":fingerprint(labels),"states":states,
                      "empty_reference":not bool(labels.data.any())}
                report["regions"].append(item)
                old_ids=set(map(int,np.unique(target.data)))-{0}
                new_ids=set(map(int,np.unique(labels.data)))-{0}
                if old_ids!=new_ids:
                    blockers.append({"case":case.id,"region":region["component"],"state":"LABEL_LOST_IN_RESAMPLING"})
                    continue
                if item["empty_reference"] and not any(v=="absent" for v in states.values()):
                    blockers.append({"case":case.id,"region":region["component"],"state":"NO_NEGATIVE_SUPERVISION"})
                    continue
                if total>d["max_total_output_voxels"]:
                    blockers.append({"case":case.id,"region":region["component"],"state":"TOTAL_OUTPUT_BUDGET_EXCEEDED"})
                    continue
                im,lab=data/(cid+"-image.npz"),data/(cid+"-reference.npz")
                write_volume(fine,im); write_volume(labels,lab)
                row={"id":cid,"group":case.group,"split":case.split,
                     "image":im.relative_to(stage).as_posix(),"reference":lab.relative_to(stage).as_posix(),
                     "image_sha256":digest(im),"reference_sha256":digest(lab)}
                rows.append(row)
                declarations[cid]={"reviewed":True,"image_sha256":row["image_sha256"],
                                   "reference_sha256":row["reference_sha256"],"states":states}
                item["output_case"]=cid
            reports.append(report)
        coverage=None
        if not blockers:
            dump_json(stage/"dataset.json",{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
            dump_json(stage/"declaration.json",{"schema":"eonmedimage.ai.partial-development.v1",
                        "class_ids":LABELS,"cases":declarations})
            try:
                _,_,coverage=development(stage/"dataset.json",stage/"declaration.json",d["roi"]["max_roi_voxels"])
            except ValueError as exc:
                blockers.append({"state":"DERIVED_DEVELOPMENT_VALIDATION_FAILED","error_type":type(exc).__name__})
        if blockers:
            import shutil
            shutil.rmtree(data)
            (stage/"dataset.json").unlink(missing_ok=True)
            (stage/"declaration.json").unlink(missing_ok=True)
            # Preserve all diagnostic rows, but no partial trainable dataset.
            for r in reports:
                for region in r["regions"]:
                    region.pop("output_case",None)
        if digest(plan_path)!=sha or digest(d["dataset"])!=plan["dataset_sha256"] or digest(d["declaration"])!=plan["declaration_sha256"]:
            raise ValueError("detail inputs changed during preparation")
        assets={p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        result={"schema":SCHEMA+".receipt","plan_sha256":sha,
                "state":"READY_NOT_TRAINED" if not blockers else "BLOCKED_NO_TRAINABLE_DATASET",
                "total_output_voxels":total,"cases":reports,"blockers":blockers,
                "positive_group_coverage":coverage,"assets":assets,
                "scope":"development crops from frozen candidate regions; resampling does not create anatomical detail"}
        dump_json(stage/"receipt.json",result)
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        os.rename(stage,root)
    return result


def check(root,receipt_sha256):
    root=Path(root)
    if root.is_symlink() or digest(root/"receipt.json")!=receipt_sha256 or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("detail receipt identity differs")
    r=_read(root/"receipt.json")
    actual={p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p!=root/"receipt.json"}
    if r["schema"]!=SCHEMA+".receipt" or r["assets"]!=actual:
        raise ValueError("derived data assets differ")
    if r["state"]=="READY_NOT_TRAINED":
        _,_,coverage=development(root/"dataset.json",root/"declaration.json",
                                 max_case_voxels=r["total_output_voxels"])
        if coverage!=r["positive_group_coverage"] or r["blockers"]:
            raise ValueError("derived development coverage differs")
    elif r["state"]!="BLOCKED_NO_TRAINABLE_DATASET" or actual or not r["blockers"]:
        raise ValueError("invalid blocked preparation receipt")
    return r


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("freeze"); a.add_argument("spec"); a.add_argument("plan")
    a=sub.add_parser("prepare"); a.add_argument("plan"); a.add_argument("sha256"); a.add_argument("output")
    a=sub.add_parser("check"); a.add_argument("root"); a.add_argument("receipt_sha256")
    a=p.parse_args(argv)
    r=(freeze(a.spec,a.plan) if a.command=="freeze" else prepare(a.plan,a.sha256,a.output)
       if a.command=="prepare" else check(a.root,a.receipt_sha256))
    print(json.dumps(r,allow_nan=False))
    return 2 if r["state"]=="BLOCKED_NO_TRAINABLE_DATASET" else 0


if __name__=="__main__":
    raise SystemExit(main())
