"""Frozen matched development-only ablations using the existing trainer.

Each arm is independently runnable and completed model assets are never
retrained. The existing trainer does not support mid-epoch recovery.
"""
import argparse
import json
import os
import re
from pathlib import Path

from ..exchange.bundle import digest
from .native_pair import archive_pair, verify_archive

SCHEMA = "eonmedimage.ai.partial-ablation.v1"
CODE = ("partial_training.py", "multiscale.py", "patch_training.py",
        "dataset.py", "contracts.py", "dissection_research.py")


def _read(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _code():
    return {k: digest(Path(__file__).parent/k) for k in CODE}


def _freeze(spec):
    spec = Path(spec).absolute()
    doc = _read(spec)
    if (set(doc) != {"schema", "contrast", "dataset", "declaration", "device", "policies"}
            or doc["schema"] != SCHEMA or doc["contrast"] not in ("loss", "transfer")
            or not isinstance(doc["policies"], dict) or "baseline" not in doc["policies"]
            or not 2 <= len(doc["policies"]) <= 8
            or any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,48}", k)
                   for k in doc["policies"])):
        raise ValueError("explicit named matched ablation specification required")
    policies = {k: _read(v) for k, v in doc["policies"].items()}
    base = policies["baseline"]
    vary = {"dice_weight", "thin_weight"} if doc["contrast"] == "loss" else {"transfer"}
    fixed = {k: v for k, v in base.items() if k not in vary}
    for name, policy in policies.items():
        if {k: v for k, v in policy.items() if k not in vary} != fixed:
            raise ValueError("unmatched data sampling, architecture or optimization budget")
        if name != "baseline" and all(policy[k] == base[k] for k in vary):
            raise ValueError("ablation arm does not change the declared contrast")
    if doc["contrast"] == "transfer":
        modes = [v["transfer"]["mode"] for v in policies.values()]
        if base["transfer"]["mode"] != "full" or "lora" not in modes or len(set(modes)) != len(modes):
            raise ValueError("full baseline and distinct LoRA/frozen transfer arms required")
        for v in policies.values():
            t = v["transfer"]
            if (t["mode"] not in ("full", "frozen", "lora")
                    or t["encoder_sha256"] != base["transfer"]["encoder_sha256"]
                    or digest(t["encoder_path"]) != t["encoder_sha256"]):
                raise ValueError("same trusted pretrained encoder required")
    else:
        # The marginal CE objective remains active in every arm. This
        # contrast isolates its Dice/thin-positive weighting, not naive CE
        # against deliberately incorrect background annotations.
        if base["dice_weight"] != 0 or base["thin_weight"] != 0:
            raise ValueError("loss baseline must be marginal CE only")
    from .dataset import load_manifest
    cases = load_manifest(doc["dataset"], verify=False)
    if {c.split for c in cases} != {"train", "validation"}:
        raise ValueError("no held-out cases in ablation development manifest")
    return {"schema": SCHEMA+".plan", "spec": str(spec), "spec_sha256": digest(spec),
            "contrast": doc["contrast"], "dataset": doc["dataset"],
            "dataset_sha256": digest(doc["dataset"]), "declaration": doc["declaration"],
            "declaration_sha256": digest(doc["declaration"]), "device": doc["device"],
            "policies": {k: {"path": v, "sha256": digest(v), "policy": policies[k]}
                         for k, v in doc["policies"].items()},
            "code": _code(), "runner_sha256": digest(Path(__file__))}


def create(spec, destination):
    plan = _freeze(spec)
    root = Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    sha = archive_pair(root/"plan.json", plan)
    return {"plan_sha256": sha, "arms": list(plan["policies"]),
            "state": "FROZEN_NOT_TRAINED"}


def _plan(root, sha):
    root = Path(root).absolute()
    if root.is_symlink() or digest(root/"plan.json") != sha:
        raise ValueError("ablation plan identity differs")
    plan = _read(root/"plan.json")
    if plan != _freeze(plan["spec"]):
        raise ValueError("frozen ablation inputs or implementation differ")
    return root, plan


def _receipt(root, plan, name):
    out = root/name
    if out.is_symlink():
        raise ValueError("unsafe arm directory")
    r = _read(out/"receipt.json")
    arm = plan["policies"][name]
    if (r.get("schema") != "eonmedimage.ai.partial-training.v1"
            or r.get("state") != "TRAINED_DEVELOPMENT_NOT_HELD_OUT_QUALIFIED"
            or r["input_sha256"] != {"dataset": plan["dataset_sha256"],
                                      "declaration": plan["declaration_sha256"],
                                      "policy": arm["sha256"]}
            or r["policy"] != arm["policy"] or r["device"] != plan["device"]
            or r["code_sha256"] != plan["code"] or set(r["assets"]) != {"model.pt", "encoder.pt"}):
        raise ValueError("arm receipt differs from frozen plan")
    for name_, sha in r["assets"].items():
        p = out/name_
        if p.is_symlink() or not p.is_file() or digest(p) != sha:
            raise ValueError("trained asset identity differs")
    history = r["history"]
    if len(history) != arm["policy"]["epochs"] or [v["epoch"] for v in history] != list(range(1, len(history)+1)):
        raise ValueError("incomplete training history")
    import math
    if any(not math.isfinite(v[k]) for v in history for k in ("train_loss", "validation_loss")):
        raise ValueError("nonfinite training history")
    if r["best_validation_loss"] != min(v["validation_loss"] for v in history):
        raise ValueError("best validation receipt differs")
    return {"state": "DEVELOPMENT_ASSETS_CHECKED", "receipt_sha256": digest(out/"receipt.json"),
            "parameters": r["parameters"], "best_own_objective_validation_loss": r["best_validation_loss"],
            "optimizer_updates": sum(v["train_informative_patches"] for v in history)}


def run_arm(root, sha, arm):
    root, plan = _plan(root, sha)
    if arm not in plan["policies"]:
        raise ValueError("unknown frozen ablation arm")
    lock = root/(arm+".lock")
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        out = root/arm
        if not out.exists() and not out.is_symlink():
            from .partial_training import train
            train(plan["dataset"], plan["declaration"], plan["policies"][arm]["path"],
                  out, device=plan["device"])
        return _receipt(root, plan, arm)
    finally:
        lock.unlink(missing_ok=True)


def status(root, sha):
    root, plan = _plan(root, sha)
    rows = {}
    for name in plan["policies"]:
        lock = root/(name+".lock")
        if lock.exists() or lock.is_symlink():
            rows[name] = {"state": "LOCKED_INSPECT_LOCAL_PROCESS"}
        elif not (root/name).exists() and not (root/name).is_symlink():
            rows[name] = {"state": "NOT_PRESENT"}
        else:
            try:
                rows[name] = _receipt(root, plan, name)
            except Exception as exc:
                rows[name] = {"state": "INVALID_OR_PARTIAL", "error_type": type(exc).__name__}
    complete = all(r["state"] == "DEVELOPMENT_ASSETS_CHECKED" for r in rows.values())
    return {"plan_sha256": sha, "contrast": plan["contrast"], "arms": rows,
            "all_assets_checked": complete,
            "matched_optimizer_updates": complete and len({r["optimizer_updates"] for r in rows.values()}) == 1,
            "scope": "development receipts only; own loss objectives may differ; no held-out superiority or automatic rerun"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("plan")
    a.add_argument("spec")
    a.add_argument("output")
    for cmd in ("run", "status"):
        a = sub.add_parser(cmd)
        a.add_argument("root")
        a.add_argument("sha256")
        if cmd == "run":
            a.add_argument("arm")
    a = p.parse_args(argv)
    r = (create(a.spec, a.output) if a.command == "plan" else
         run_arm(a.root, a.sha256, a.arm) if a.command == "run" else status(a.root, a.sha256))
    print(json.dumps(r, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
