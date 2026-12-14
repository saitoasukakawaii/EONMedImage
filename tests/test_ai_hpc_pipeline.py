import json
import os
import subprocess
import sys

import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import partial_hpc_pipeline as pipe
from eonmedimage.exchange.bundle import dump_json,digest
from test_ai_partial_hpc import fixture


def policy(root,world,checkpoint=True,depth=2):
    ds,dec,p=fixture(root,world)
    d=json.loads(p.read_text())
    d["execution"].update(nodes=1,ranks_per_node=world,prefetch_depth=depth,
                          async_copy=False,max_host_batch_bytes=100000,
                          activation_checkpoint=checkpoint)
    dump_json(p,d)
    return ds,dec,p


def test_prefetch_activation_and_epoch_resume(tmp_path):
    torch.set_num_threads(1)
    ds,dec,p=policy(tmp_path,1)
    a=tmp_path/"a"; sha=pipe.create(ds,dec,p,a)["contract_sha256"]
    pipe.run(a,sha,max_epochs=1)
    old=digest(a/"epoch-000001/checkpoint.pt")
    pipe.run(a,sha,max_epochs=1)
    r=pipe.verify_final(a,sha)
    assert r["schema"]=="eonmedimage.ai.partial-hpc.v2.final"
    assert digest(a/"epoch-000001/checkpoint.pt")==old
    q=json.loads(p.read_text())
    q["execution"].update(prefetch_depth=0,activation_checkpoint=False)
    other=tmp_path/"other.json"; dump_json(other,q)
    b=tmp_path/"b"; sb=pipe.create(ds,dec,other,b)["contract_sha256"]
    pipe.run(b,sb,max_epochs=2)
    t=pipe.verify_final(b,sb)
    assert r["history"]==t["history"]
    s1=torch.load(a/"final/model.pt",map_location="cpu",weights_only=True)
    s2=torch.load(b/"final/model.pt",map_location="cpu",weights_only=True)
    assert all(torch.equal(s1[k],s2[k]) for k in s1)


def test_real_two_rank_prefetch_and_layout(tmp_path):
    ds,dec,p=policy(tmp_path,2)
    root=tmp_path/"run"; sha=pipe.create(ds,dec,p,root)["contract_sha256"]
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
                    "-m","eonmedimage.ai_pipeline.partial_hpc_pipeline","run",str(root),sha,"--max-epochs","2"],
                   env=env,check=True,timeout=180)
    assert pipe.verify_final(root,sha)["history"][0]["optimizer_updates"]==1
    r=json.loads((root/"runtime.json").read_text())
    assert [(x["node"],x["local_rank"]) for x in r]==[(0,0),(0,1)]


def test_bad_node_layout_and_budget(tmp_path):
    ds,dec,p=policy(tmp_path,2)
    d=json.loads(p.read_text()); d["execution"]["nodes"]=2
    dump_json(p,d)
    with pytest.raises(ValueError,match="policy"):
        pipe.create(ds,dec,p,tmp_path/"bad")
    d["execution"]["nodes"]=1; d["execution"]["max_host_batch_bytes"]=1
    dump_json(p,d)
    with pytest.raises(ValueError,match="host budget"):
        pipe.create(ds,dec,p,tmp_path/"bad2")
