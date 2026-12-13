"""Fast contract tests, not substitutes for the public CTA/GPU study."""
import json
from pathlib import Path
import pytest
from eonmedimage.ai_pipeline import graz_study as s
from eonmedimage.exchange.bundle import dump_json,digest

def test_frozen_splits():
    all_cases=sum(s.FULL_SPLIT.values(),[])
    assert len(all_cases)==40 and set(all_cases)==set(range(1,41))
    assert [len(s.FULL_SPLIT[k]) for k in ("train","validation","test")]==[24,8,8]
    assert not set(sum(s.PILOT_SPLIT.values(),[]))&set(s.FULL_SPLIT["test"])
    assert s.LABELS=={"background":0,"true_lumen":1,"false_lumen":2}

def test_inventory_rejects_tamper(tmp_path):
    pre=tmp_path/"preprocessed"; pre.mkdir()
    a=pre/"immutable.bin"; a.write_bytes(b"original")
    manifest=tmp_path/"preprocessed-inventory.json"
    dump_json(manifest,{"immutable.bin":digest(a)})
    receipt={"inventory_sha256":digest(manifest)}
    s._check_preprocessed(tmp_path,receipt)
    (pre/"derived-cache.bin").write_bytes(b"added")
    s._check_preprocessed(tmp_path,receipt)
    a.write_bytes(b"changed")
    with pytest.raises(ValueError,match="asset changed"): s._check_preprocessed(tmp_path,receipt)

def test_prepare_contract_freezes_accuracy_and_runtime(tmp_path,monkeypatch):
    py=tmp_path/"python"; prep=tmp_path/"prep"; train=tmp_path/"train"
    for path in (py,prep,train): path.write_text("test-double")
    probe={"hardware":{"memory_bytes":24*1024**3},"device":"cuda:0"}
    monkeypatch.setattr(s,"probe_runtime",lambda *a,**k:probe)
    opts={"python":py,"preprocess_executable":prep,"train_executable":train,"min_dice":.77}
    root=s.prepare_study(tmp_path/"study",**opts)
    _,c=s._contract(root)
    assert c["min_dice"]==.77 and c["split"]==s.FULL_SPLIT
    assert s.prepare_study(root,reuse=True,**opts)==root
    with pytest.raises(ValueError,match="differs"):
        s.prepare_study(root,reuse=True,**{**opts,"min_dice":.8})
    probe["hardware"]["memory_bytes"]=4*1024**3
    with pytest.raises(ValueError,match="runtime identity"): s._contract(root)
