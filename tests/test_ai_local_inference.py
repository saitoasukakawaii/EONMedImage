import json
import numpy as np
import pytest

from eonmedimage.ai_pipeline import local_inference as li,trt_cache
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.workbench import command


def test_cache_inventory_requires_serialized_engine(tmp_path):
    with pytest.raises(ValueError,match="serialized"):
        trt_cache._inventory(tmp_path)
    p=tmp_path/"a.engine"; p.write_bytes(b"fixture-not-a-real-engine")
    assert trt_cache._inventory(tmp_path)=={"a.engine":digest(p)}


def test_cache_inventory_rejects_symlink(tmp_path):
    p=tmp_path/"a.engine"; p.write_bytes(b"fixture-not-a-real-engine")
    try:
        (tmp_path/"alias.engine").symlink_to(p)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows account lacks the privilege to create symbolic links")
    with pytest.raises(ValueError,match="unsafe"):
        trt_cache._inventory(tmp_path)


def test_gui_whitelisted_inference_and_raw_hash(tmp_path):
    a=command("AI local inference",[str(tmp_path/"req.json"),str(tmp_path/"out")])
    assert a[1:4]==["-m","eonmedimage.ai_pipeline.local_inference","run"]
    b=command("AI check candidate",[str(tmp_path/"req.json"),str(tmp_path/"out"),"a"*64])
    assert b[-1]=="a"*64 and b[3]=="check"
    with pytest.raises(ValueError,match="SHA256"):
        command("AI check candidate",["a","b","invalid"])


def test_real_hpc_v2_slab_service_and_verify(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch"); torch.set_num_threads(1)
    from eonmedimage.ai_pipeline import partial_hpc_pipeline as pipe
    from eonmedimage.core.image import ImageVolume,Spatial
    from eonmedimage.io.volume import write_volume,read_volume
    from test_ai_hpc_pipeline import policy
    ds,dec,p=policy(tmp_path,1)
    source=tmp_path/"source"
    sha=pipe.create(ds,dec,p,source)["contract_sha256"]; pipe.run(source,sha,max_epochs=2)
    image=tmp_path/"probe.npz"
    write_volume(ImageVolume(np.random.default_rng(2).normal(size=(7,5,6)).astype(np.float32),
                 Spatial([1,2,3],[1.,2.,3.])),image)
    req=tmp_path/"request.json"
    dump_json(req,{"schema":li.SCHEMA,"image":str(image),"image_sha256":digest(image),
         "backend":"torch-slab","device":"cpu",
         "model":{"name":"hpc2","run":str(source/"final"),"receipt_sha256":digest(source/"final/receipt.json"),
                  "development_manifest":str(ds)},
         "settings":{"roi_size":[5,5,5],"precision":"fp32","overlap":.5,"batch_windows":2,
                     "slab_depth":2,"scratch":str(tmp_path),"max_disk_bytes":1000000,
                     "max_host_bytes":1000000,"max_windows":100}})
    out=tmp_path/"result"; r=li.run(req,out)
    assert r["state"]=="UNREVIEWED_CANDIDATE"
    assert read_volume(out/"prediction.npz","label").spatial.same(read_volume(image).spatial)
    assert not (out/"ground_truth.npz").exists()
    monkeypatch.setattr(li,"_torch",lambda *a:pytest.fail("verification must not infer"))
    assert li.check(req,out,r["evidence_sha256"])==r
    d=json.loads(req.read_text()); d["settings"]["overlap"]=.1; dump_json(req,d)
    with pytest.raises(ValueError,match="request differs"):
        li.check(req,out,r["evidence_sha256"])
