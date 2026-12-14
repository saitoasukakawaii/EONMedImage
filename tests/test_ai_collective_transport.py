import json
import os
import subprocess
import sys

import pytest

from eonmedimage.ai_pipeline import collective_transport as ct
from eonmedimage.exchange.bundle import digest,dump_json


def policy():
    return {"schema":ct.SCHEMA,"device":"cpu","nodes":1,"ranks_per_node":2,"world_size":2,
            "dtype":"fp32","operations":["all_reduce","all_gather"],"payload_elements":[16,1024],
            "warmup":1,"repeats":3,"max_buffer_bytes":100000,"timeout_s":120}


def test_bandwidth_and_budget():
    p=policy()
    r=ct._stats([[.001,.002,.003],[.002,.001,.004]],p,"all_reduce",1024)
    assert r["median_max_rank_s"]==.002
    assert r["logical_gb_s"]==pytest.approx(4096/.002/1e9)
    assert r["conventional_bus_gb_s"]==r["logical_gb_s"]
    assert ct._stats([[.001]*3,[.002]*3],p,"all_gather",1024)["logical_collective_bytes"]==8192
    with pytest.raises(ValueError,match="budget"): ct._policy({**p,"max_buffer_bytes":1})


def test_actual_gloo_transport_and_receipt_replay(tmp_path):
    pytest.importorskip("torch")
    p=tmp_path/"spec.json"; dump_json(p,policy())
    output=tmp_path/"measurements.json"
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
                    "-m","eonmedimage.ai_pipeline.collective_transport","run",str(p),str(output)],
                   check=True,timeout=180,env=env)
    r=ct.verify(p,output,digest(output))
    assert len(r["measurements"])==4
    assert all(v["all_iterations_correct"] and v["logical_gb_s"]>0 for v in r["measurements"])
    changed=json.loads(output.read_text()); changed["measurements"][0]["logical_gb_s"]*=2
    bad=tmp_path/"bad.json"; dump_json(bad,changed)
    with pytest.raises(ValueError,match="arithmetic"): ct.verify(p,bad,digest(bad))
