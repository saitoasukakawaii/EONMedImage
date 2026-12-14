import numpy as np
import pytest

from eonmedimage.ai_pipeline import resident_inference as ri,local_inference as li
from eonmedimage.ai_pipeline import ModelSpec,write_evidence
from eonmedimage.core.image import ImageVolume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume


def test_actual_resident_reuse_and_strict_model_identity(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch"); torch.set_num_threads(1)
    from eonmedimage.ai_pipeline import partial_hpc_pipeline as hp
    from test_ai_hpc_pipeline import policy
    ds,dec,p=policy(tmp_path,1)
    source=tmp_path/"source"; sha=hp.create(ds,dec,p,source)["contract_sha256"]
    hp.run(source,sha,max_epochs=2)
    model={"name":"hpc2","run":str(source/"final"),"receipt_sha256":digest(source/"final/receipt.json"),
           "development_manifest":str(ds)}
    jobs=[]
    for i in range(2):
        im=tmp_path/f"image{i}.npz"
        write_volume(ImageVolume(np.random.default_rng(i).normal(size=(6,5,6)).astype(np.float32)),im)
        q=tmp_path/f"request{i}.json"
        dump_json(q,{"schema":li.SCHEMA,"image":str(im),"image_sha256":digest(im),
          "backend":"torch-slab","device":"cpu","model":model,
          "settings":{"roi_size":[5,5,5],"precision":"fp32","overlap":.5,"batch_windows":2,
                       "slab_depth":2,"scratch":str(tmp_path),"max_disk_bytes":1000000,
                       "max_host_bytes":1000000,"max_windows":100}})
        jobs.append({"id":f"C{i}","request":str(q),"request_sha256":digest(q)})
    spec=tmp_path/"spec.json"
    dump_json(spec,{"schema":ri.SCHEMA,"device":"cpu","max_resident_models":1,"max_resident_bytes":1000000,"jobs":jobs})
    out=tmp_path/"batch"; cs=ri.create(spec,out)["contract_sha256"]
    r=ri.run(out,cs,max_jobs=2)
    assert r["invocation"]["weight_loads"]==1 and r["invocation"]["cache_hits"]==1
    assert all(v["state"] in ("COMPLETE","GATE_FAILED") for v in r["jobs"])
    saved=[digest(out/j["id"]/"receipt.json") for j in jobs]
    monkeypatch.setattr(ri,"_execute",lambda *a:pytest.fail("completed jobs must not infer"))
    assert ri.run(out,cs,max_jobs=2)["invocation"]["weight_loads"]==0
    assert [digest(out/j["id"]/"receipt.json") for j in jobs]==saved
    # A self-consistent evidence pack with the correct request but wrong
    # model metadata is still rejected.
    request,image,rs=li._request(jobs[0]["request"])
    wrong=tmp_path/"wrong"
    write_evidence(wrong,image,image.with_data(np.ones(image.shape,np.uint32),"label"),
                   ModelSpec("fixture","wrong","1","a"*64,"CT_BODY",(1,2,3,4,5,6),()),
                   configuration={"request_sha256":rs,"request":request},device="cpu")
    with pytest.raises(ValueError,match="model identity"):
        li.check(jobs[0]["request"],wrong,digest(wrong/"manifest.json"))
