import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import runtime_benchmark as rb
from eonmedimage.ai_pipeline.prefetch import ordered_batches,device_batches
from eonmedimage.exchange.bundle import digest,dump_json


def policy(world=1):
    return {"schema":rb.SCHEMA,"scaling":"strong","device":"cpu","world_size":world,
            "precision":"fp32","compile":"none","channels":4,"patch_size":[4,4,4],
            "batch":2,"warmup_steps":1,"measured_steps":2,"seed":11,"learning_rate":.001,
            "prefetch_depth":2,"async_copy":False,"max_host_batch_bytes":100000}


def test_ordered_prefetch_and_budget():
    def load(i):
        return np.full((1,1,2,2,2),i,np.float32),np.zeros((1,2,2,2),np.int64)
    with ordered_batches(range(5),load,depth=2,max_batch_bytes=1000) as batches:
        assert [float(x.mean()) for x,y in device_batches(batches,"cpu",async_copy=False)]==list(range(5))
    with pytest.raises(ValueError,match="over-budget"):
        with ordered_batches([0],load,depth=1,max_batch_bytes=1) as batches:
            next(batches)


def test_strong_samples_and_real_gloo_scaling(tmp_path):
    torch.set_num_threads(1)
    a=policy(); b=policy(2)
    x,y=rb._batch(a,2,0,2)
    pieces=[rb._batch(b,2,i,1) for i in range(2)]
    assert np.array_equal(x,np.concatenate([v[0] for v in pieces]))
    assert np.array_equal(y,np.concatenate([v[1] for v in pieces]))
    paths=[]
    for p in (a,b):
        spec=tmp_path/f"s{p['world_size']}.json"
        out=tmp_path/f"r{p['world_size']}.json"
        dump_json(spec,p)
        if p["world_size"]==1:
            r=rb.run(spec,out)
            assert r["measured_samples"]==4 and r["samples_per_s"]>0
        else:
            env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
            subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
                            "-m","eonmedimage.ai_pipeline.runtime_benchmark","run",str(spec),str(out)],
                           env=env,check=True,timeout=180)
        paths.append({"path":str(out),"sha256":digest(out)})
    report=rb.compare(paths)
    assert report["measurements"][0]["scaling_efficiency"]==1.
    assert report["measurements"][1]["global_batch"]==2
    assert report["measurements"][1]["throughput_speedup"]>0
    bad=json.loads((tmp_path/"r2.json").read_text()); bad["samples_per_s"]*=2
    p=tmp_path/"bad.json"; dump_json(p,bad)
    with pytest.raises(ValueError,match="inconsistent"):
        rb.compare([paths[0],{"path":str(p),"sha256":digest(p)}])


def test_compile_backend_smoke(tmp_path):
    torch.set_num_threads(1)
    p=policy(); p["compile"]="eager"; p["batch"]=1
    spec=tmp_path/"spec.json"; dump_json(spec,p)
    r=rb.run(spec,tmp_path/"result.json")
    assert r["measured_samples"]==2
