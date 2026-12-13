"""Bind the actual native nnU-Net checkpoint format and resume candidate.

Pinned upstream writes safetensors; older installations may write .pth.
Never rename a file to pretend it is another format, and never accept
ambiguous same-stem checkpoints. Trusted local model assets only.
"""
import json,sys,subprocess
from pathlib import Path
from ..exchange.bundle import digest

def find_checkpoint(fold,stem,*,required=True):
    if stem not in ("checkpoint_final","checkpoint_latest","checkpoint_best"):
        raise ValueError("supported checkpoint role required")
    folder=Path(fold)
    paths=[folder/(stem+s) for s in (".safetensors",".pth")]
    if any(p.is_symlink() or (p.exists() and not p.is_file()) for p in paths):
        raise ValueError("unsafe checkpoint asset")
    found=[p for p in paths if p.is_file()]
    if len(found)>1: raise ValueError("ambiguous checkpoint formats; isolate one trusted format")
    if not found:
        if required: raise FileNotFoundError(f"missing {stem} checkpoint")
        return None
    return found[0]

def exact_checkpoint(fold,name):
    """Require the actual approved basename; no extension fallback."""
    if not isinstance(name,str) or Path(name).name!=name or Path(name).suffix not in (".safetensors",".pth"):
        raise ValueError("local nnU-Net checkpoint basename required")
    p=Path(fold)/name
    if p.is_symlink() or not p.is_file(): raise ValueError("approved checkpoint asset missing")
    return p

def final_receipt(fold):
    p=find_checkpoint(fold,"checkpoint_final")
    return {"checkpoint_name":p.name,"checkpoint_sha256":digest(p)}

def check_final(fold,receipt):
    # Legacy receipts lacked the actual basename; resolve strictly.
    p=exact_checkpoint(fold,receipt["checkpoint_name"]) if "checkpoint_name" in receipt else find_checkpoint(fold,"checkpoint_final")
    if p.stem!="checkpoint_final" or p!=find_checkpoint(fold,"checkpoint_final") or digest(p)!=receipt["checkpoint_sha256"]:
        raise ValueError("final checkpoint identity differs")
    return p

def resume_candidate(fold,expected_sha256,*,python=None):
    """Ask the installed pinned runtime which checkpoint -c will load.

    A single candidate has no role ambiguity. When both latest and best
    exist, the upstream choice can depend on stored epochs. Use the actual
    upstream selector in the declared interpreter, not mtime or filename.
    A legacy runtime lacking the selector fails closed for multiple choices.
    """
    folder=Path(fold).absolute()
    if find_checkpoint(folder,"checkpoint_final",required=False) is not None:
        raise ValueError("final checkpoint already exists; do not resume")
    choices=[p for stem in ("checkpoint_latest","checkpoint_best") if (p:=find_checkpoint(folder,stem,required=False)) is not None]
    if not choices: raise ValueError("checkpoint missing or digest mismatch; no cold restart")
    if len(choices)==1:
        chosen=choices[0]
        # The older upstream continuation path may ignore a lone best
        # checkpoint; require its actual selection in this case too.
        must_probe=chosen.stem=="checkpoint_best" or chosen.suffix==".safetensors"
    else:
        must_probe=True
    if must_probe:
        exe=Path(python or sys.executable).absolute()
        if not exe.is_file(): raise ValueError("installed continuation interpreter required")
        code=("import json,sys; from nnunetv2.run.run_training import _checkpoint_to_continue_from as select; "
              "print(json.dumps(select(sys.argv[1])))")
        result=subprocess.run([str(exe),"-c",code,str(folder)],capture_output=True,text=True,check=False,timeout=120)
        if result.returncode: raise ValueError("cannot verify upstream continuation selector")
        try: name=json.loads(result.stdout.splitlines()[-1])
        except (ValueError,IndexError): raise ValueError("invalid upstream checkpoint selection") from None
        chosen=Path(name).absolute() if isinstance(name,str) else None
        if chosen not in choices: raise ValueError("upstream selected an unapproved checkpoint role")
    if digest(chosen)!=expected_sha256: raise ValueError("upstream resume checkpoint digest mismatch; no cold restart")
    return chosen
