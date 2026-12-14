import os
import subprocess
import sys

import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import shard_replay as sr
from eonmedimage.exchange.bundle import digest,dump_json


def test_actual_two_rank_cpu_dcp_control(tmp_path):
    spec=tmp_path/"spec.json"
    dump_json(spec,{"schema":sr.SCHEMA,"mode":"ddp_cpu_control","world_size":2,
                    "channels":4,"patch_size":[4,4,4],"seed":12,"learning_rate":.001})
    out=tmp_path/"run"
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
                    "-m","eonmedimage.ai_pipeline.shard_replay","run",str(spec),str(out)],
                   env=env,check=True,timeout=180)
    r=sr.verify(spec,out,digest(out/"result.json"))
    assert r["passed"] and r["policy"]["mode"]=="ddp_cpu_control"
    assert all(v["dtensor_parameters"]==0 for v in r["ranks"])
    p=next((out/"dcp").glob("*.distcp"))
    with p.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError,match="contract"):
        sr.verify(spec,out,r["result_sha256"])
