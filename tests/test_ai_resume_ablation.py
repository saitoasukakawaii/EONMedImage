import copy
import json

import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import resumable_ablation as ra
from eonmedimage.ai_pipeline import dissection_ensemble as ens
from eonmedimage.exchange.bundle import digest,dump_json
from test_ai_partial_resume import fixture


def test_actual_matched_transfer_arms_and_v2_ensemble_loader(tmp_path):
    torch.set_num_threads(1)
    manifest,declaration,policy=fixture(tmp_path,transfer=True)
    lora=json.loads(policy.read_text())
    full=copy.deepcopy(lora)
    t=full["base"]["transfer"]
    t["mode"]="full"
    t.pop("rank"); t.pop("alpha")
    p=tmp_path/"full.json"; dump_json(p,full)
    spec=tmp_path/"ablation.json"
    doc={"schema":ra.SCHEMA,"contrast":"transfer","dataset":str(manifest),
         "declaration":str(declaration),"device":"cpu",
         "policies":{"baseline":str(p),"lora":str(policy)},
         "resources":{"partition":"cpu","cpus":1,"memory_gib":4,"walltime_minutes":30,
                      "max_epochs_per_job":2}}
    dump_json(spec,doc)
    root=tmp_path/"run"; sha=ra.create(spec,root)["plan_sha256"]
    assert "gpu:1" not in (root/"baseline.sh").read_text()
    assert not ra.status(root,sha)["all_assets_checked"]
    for arm in ("baseline","lora"):
        assert ra.run_arm(root,sha,arm)["epochs_completed"]==2
        assert ra.run_arm(root,sha,arm)["epochs_completed"]==3
        before=digest(root/"arms"/arm/"final/receipt.json")
        assert ra.run_arm(root,sha,arm)["epochs_completed"]==3
        assert digest(root/"arms"/arm/"final/receipt.json")==before
        entry={"name":arm,"run":str(root/"arms"/arm/"final"),"receipt_sha256":before,
               "development_manifest":str(manifest)}
        receipt,model=ens._model(entry)
        assert model.revision=="2" and receipt["best_epoch"]>=1
    result=ra.status(root,sha)
    assert result["all_assets_checked"] and result["matched_optimizer_updates"]
    assert result["arms"]["baseline"]["optimizer_updates"]==6
    (root/"lora.sh").write_text("tampered")
    with pytest.raises(ValueError,match="script differs"):
        ra.status(root,sha)


def test_mismatched_optimization_budget_blocks_plan(tmp_path):
    torch.set_num_threads(1)
    manifest,declaration,policy=fixture(tmp_path)
    a=json.loads(policy.read_text()); b=copy.deepcopy(a)
    a["geometry"]={"volume_weight":0.,"interface_weight":0.}
    b["base"]["epochs"]+=1
    x,y=tmp_path/"a.json",tmp_path/"b.json"
    dump_json(x,a); dump_json(y,b)
    spec=tmp_path/"spec.json"
    dump_json(spec,{"schema":ra.SCHEMA,"contrast":"geometry","dataset":str(manifest),
                    "declaration":str(declaration),"device":"cpu",
                    "policies":{"baseline":str(x),"geometry":str(y)},
                    "resources":{"partition":"cpu","cpus":1,"memory_gib":4,
                                 "walltime_minutes":30,"max_epochs_per_job":1}})
    with pytest.raises(ValueError,match="unmatched"):
        ra.create(spec,tmp_path/"run")
