"""Local research release freeze: pinned source revisions and verified evidence.

Does not publish, tag, upload, run a solver or certify clinical use.
Git source identity is not proof that an executable was built from it.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from ..exchange.bundle import digest
from .native_pair import archive_pair,verify_archive

SCHEMA="eonmedimage.ai.research-freeze.v1"
REPOS=("EONMedImage","EONMesh","EONSim-new")


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _git(entry):
    if set(entry)!={"checkout","commit"} or not re.fullmatch(r"[0-9a-f]{40}",entry["commit"]):
        raise ValueError("explicit pinned source checkout required")
    root=Path(entry["checkout"])
    if root.is_symlink() or not root.is_absolute() or not root.is_dir():
        raise ValueError("absolute trusted checkout required")
    def git(*args):
        r=subprocess.run(["git","-C",str(root),*args],check=True,capture_output=True,text=True,timeout=30)
        return r.stdout.strip()
    if git("rev-parse","HEAD")!=entry["commit"] or git("status","--porcelain","--untracked-files=all"):
        raise ValueError("source checkout differs or is dirty")
    return root.resolve()


def audit(spec):
    from .research_candidate import audit as candidate
    from importlib.util import find_spec
    sha=digest(spec); d=_read(spec)
    if set(d)!={"schema","candidate_spec","candidate_archive","candidate_sha256","sources","solver","solver_sha256"} or d["schema"]!=SCHEMA or set(d["sources"])!=set(REPOS):
        raise ValueError("explicit cross-repository research freeze required")
    r=candidate(d["candidate_spec"])
    verify_archive(d["candidate_archive"],d["candidate_sha256"],r)
    blockers=list(r["blockers"])
    commits={}; source_roots={}
    for name in REPOS:
        try:
            source_roots[name]=_git(d["sources"][name])
            commits[name]=d["sources"][name]["commit"]
        except Exception as exc:
            blockers.append("source:"+name+":"+type(exc).__name__)
    if "EONMedImage" in source_roots and not Path(__file__).resolve().is_relative_to(source_roots["EONMedImage"]):
        blockers.append("EONMedImage_loaded_from_other_location")
    if "EONMesh" in source_roots:
        mesh=find_spec("eonmesh")
        if mesh is None or not mesh.origin or not Path(mesh.origin).resolve().is_relative_to(source_roots["EONMesh"]):
            blockers.append("EONMesh_loaded_from_other_location")
    if not Path(d["solver"]).is_file() or Path(d["solver"]).is_symlink() or digest(d["solver"])!=d["solver_sha256"]:
        blockers.append("solver_identity")
    # Only after a complete candidate audit: every native sensitivity arm
    # must use the exact supplied executable identity.
    if r["all_declared_candidate_gates_met"]:
        cand=_read(d["candidate_spec"])
        prop=_read(cand["stages"]["propagation"]["spec"])
        for entry in prop["pairs"].values():
            pair=_read(entry["spec"])
            for arm in ("baseline","variant"):
                q=_read(Path(pair[arm]["execution"])/"qualification.json")
                if q["run"]["solver_sha256"]!=d["solver_sha256"]:
                    blockers.append("native_solver_identity_mismatch")
    if digest(spec)!=sha:
        raise ValueError("research freeze spec changed")
    return {"schema":SCHEMA+".receipt","spec_sha256":sha,"candidate_sha256":d["candidate_sha256"],
            "source_commits":commits,"solver_sha256":d["solver_sha256"],"blockers":sorted(set(blockers)),
            "state":"LOCAL_RESEARCH_FREEZE_READY" if not blockers else "BLOCKED",
            "scope":"local source and actual solver binary identities; not authenticated build provenance, release publication or clinical approval"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("archive"); p.add_argument("--verify-sha256")
    a=p.parse_args(argv)
    r=audit(a.spec)
    sha=verify_archive(a.archive,a.verify_sha256,r) if a.verify_sha256 is not None else archive_pair(a.archive,r)
    print(json.dumps({"archive_sha256":sha,**r},allow_nan=False))
    return 0 if r["state"]=="LOCAL_RESEARCH_FREEZE_READY" else 2


if __name__=="__main__":
    raise SystemExit(main())
