import json
import os
import subprocess
import sys

import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import fsdp_development as fd,partial_hpc_pipeline as hp
from eonmedimage.exchange.bundle import digest,dump_json
from test_ai_hpc_pipeline import policy


def test_actual_ddp_development_dcp_resume(tmp_path):
    ds,dec,p=policy(tmp_path,2,checkpoint=False)
    d=json.loads(p.read_text()); d["execution"].update(hard_pool=1)
    d["training"]["ema"]=None; dump_json(p,d)
    source=tmp_path/"source"; s=hp.create(ds,dec,p,source)["contract_sha256"]
    spec=tmp_path/"spec.json"; dump_json(spec,{"schema":fd.SCHEMA,"source":str(source),"contract_sha256":s,"mode":"ddp"})
    out=tmp_path/"run"; sha=fd.create(spec,out)["contract_sha256"]
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    argv=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
          "-m","eonmedimage.ai_pipeline.fsdp_development","run",str(out),sha,"--max-epochs","1"]
    subprocess.run(argv,check=True,timeout=180,env=env)
    before=digest(out/"epoch-000001/receipt.json")
    subprocess.run(argv,check=True,timeout=180,env=env)
    assert digest(out/"epoch-000001/receipt.json")==before
    r=fd.status(out,sha)
    assert r["state"]=="DEVELOPMENT_EXPORT_CHECKED"
    assert [x["updates"] for x in r["history"]]==[1,1]
    assert all(v["dtensor_parameters"]==0 for x in r["history"] for v in x["ranks"])
    dump_json(spec,{"schema":fd.SCHEMA,"source":str(source),"contract_sha256":s,"mode":"fsdp2"})
    with pytest.raises(ValueError,match="requires CUDA"):
        fd.create(spec,tmp_path/"invalid")
