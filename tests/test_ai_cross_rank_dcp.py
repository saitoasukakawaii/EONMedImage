import os
import subprocess
import sys

import pytest
torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import cross_rank_dcp as cr
from eonmedimage.exchange.bundle import digest,dump_json


def test_state_structure_and_nonfinite():
    a={"x":torch.tensor([1.,2.]),"step":torch.tensor(1)}
    b={"x":torch.tensor([1.,2.0001]),"step":torch.tensor(1)}
    assert not cr.compare_state(a,b,atol=0.,rtol=0.)["passed"]
    assert cr.compare_state(a,b,atol=.001,rtol=0.)["passed"]
    b["step"]=torch.tensor(2)
    assert not cr.compare_state(a,b,atol=.001,rtol=0.)["passed"]
    b["x"][0]=float("nan")
    assert not cr.compare_state(a,b,atol=.001,rtol=0.)["passed"]


def test_actual_cross_world_cpu_control(tmp_path):
    spec=tmp_path/"spec.json"
    dump_json(spec,{"schema":cr.SCHEMA,"mode":"ddp_cpu_control","source_world":2,"target_world":1,
       "global_batch":2,"channels":4,"patch_size":[4,4,4],"seed":3,"learning_rate":.001,
       "atol":.0001,"rtol":.001})
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    def run(world,*args):
        subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc-per-node={world}",
                        "-m","eonmedimage.ai_pipeline.cross_rank_dcp",*map(str,args)],
                        env=env,check=True,timeout=180)
    source=tmp_path/"source"; target=tmp_path/"target"
    run(2,"save",spec,source)
    sha=digest(source/"receipt.json")
    run(1,"restore",spec,source,sha,target)
    r=cr.verify(spec,source,sha,target,digest(target/"receipt.json"))
    assert r["comparison"]["restored"]["optimizer"]["passed"]
    assert r["comparison"]["next_update"]["model"]["passed"] and r["comparison"]["passed"]
    assert len(r["ranks"])==1
    with (target/"actual.pt").open("ab") as f: f.write(b"changed")
    with pytest.raises(ValueError,match="assets"):
        cr.verify(spec,source,sha,target,r["receipt_sha256"])
