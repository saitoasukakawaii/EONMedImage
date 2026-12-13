"""Resumable full public Graz import with explicit immutable split contract."""
import json
from pathlib import Path
from ..exchange.bundle import digest,dump_json
from .graz import REV,validate_splits,import_graz
from .dataset import load_manifest

def import_full_graz(splits,destination,*,overlap_policy,reuse=False,_import=import_graz,**limits):
    selection=validate_splits(splits)
    if {i for _,i in selection}!=set(range(1,41)) or not all(splits[k] for k in ("train","validation","test")):
        raise ValueError("full 40-case cohort and nonempty train/validation/test required")
    if overlap_policy not in ("reject","true_lumen_wins"):
        raise ValueError("explicit overlap policy required")
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.graz.full.v1","revision":REV,
              "splits":{k:sorted(v) for k,v in splits.items()},"overlap_policy":overlap_policy,"limits":limits}
    if root.is_symlink(): raise ValueError("unsafe cohort directory")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("existing or changed cohort contract")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    results=[]; rows=[]
    for split,i in sorted(selection,key=lambda x:x[1]):
        folder=root/f"Case_{i:02d}"
        try:
            reused=folder.exists()
            if not reused:
                selected={k:([i] if k==split else []) for k in splits}
                _import(selected,folder,overlap_policy=overlap_policy,**limits)
            if folder.is_symlink() or any(p.is_symlink() for p in folder.rglob("*")):
                raise ValueError("unsafe case directory")
            source=json.loads((folder/"source.json").read_text())
            if source["source_revision"]!=REV or len(source["cases"])!=1 or source["cases"][0]["overlap_policy"]!=overlap_policy:
                raise ValueError("case source mismatch")
            cases=load_manifest(folder/"dataset.json",verify=True)
            if len(cases)!=1 or cases[0].id!=f"Graz_{i:02d}" or cases[0].group!=cases[0].id or cases[0].split!=split:
                raise ValueError("case split mismatch")
            case=cases[0]
            for name,sha in source["cases"][0]["source_files"].items():
                p=folder/case.id/name
                if p.name!=name or not p.is_file() or digest(p)!=sha: raise ValueError("source file mismatch")
            rows.append({"id":case.id,"group":case.group,"split":split,"image":case.image.relative_to(root).as_posix(),
                         "reference":case.reference.relative_to(root).as_posix(),"image_sha256":case.image_sha256,
                         "reference_sha256":case.reference_sha256})
            results.append({"case":i,"passed":True,"reused":reused})
        except Exception as exc:
            results.append({"case":i,"passed":False,"error_type":type(exc).__name__})
    passed=len(rows)==40
    # Publish the combined dataset only after all cases and duplicate checks pass.
    candidate=root/".dataset.tmp"
    if candidate.is_symlink(): raise ValueError("unsafe temporary manifest")
    if passed:
        dump_json(candidate,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
        try:
            load_manifest(candidate)
            candidate.replace(root/"dataset.json")
        except Exception:
            candidate.unlink(missing_ok=True); passed=False
    if not passed:
        # Do not leave an old complete manifest when a later audit failed.
        (root/"dataset.json").unlink(missing_ok=True)
    summary={"schema":"eonmedimage.ai.graz.full.receipt.v1","passed":passed,"complete_cases":len(rows),
             "cases":results,"dataset_sha256":digest(root/"dataset.json") if passed else None,
             "scope":"public CTA and TL/FL labels, not model accuracy"}
    tmp=root/".summary.tmp"
    if tmp.is_symlink(): raise ValueError("unsafe summary path")
    dump_json(tmp,summary); tmp.replace(root/"summary.json")
    return summary
