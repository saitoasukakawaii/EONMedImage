import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import partial_hpc as hpc,partial_cache
from eonmedimage.ai_pipeline.partial_data import LABELS
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume


def fixture(root,world,precision="fp32"):
    rows=[]; declarations={}
    for i,split in enumerate(("train","train","validation")):
        a=np.zeros((5,5,5),np.uint8)
        if i!=1:
            a[1:4,1:4,1:3]=1; a[2,2,3]=3
        image=ImageVolume(a.astype(np.float32)*10+i,Spatial(spacing=[1.,2.,3.]))
        p,q=root/f"i{i}.npz",root/f"r{i}.npz"
        write_volume(image,p); write_volume(image.with_data(a,"label"),q)
        row={"id":f"C{i}","group":f"G{i}","split":split,"image":p.name,"reference":q.name,
             "image_sha256":digest(p),"reference_sha256":digest(q)}
        rows.append(row)
        declarations[row["id"]]={"reviewed":True,"image_sha256":row["image_sha256"],
           "reference_sha256":row["reference_sha256"],
           "states":{k:("present" if i!=1 else "absent") if j==1 else
                     ("partial" if i!=1 else "unknown") if j==3 else "unknown" for k,j in LABELS.items()}}
    ds,dec,policy=(root/k for k in ("dataset.json","declaration.json","policy.json"))
    dump_json(ds,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    dump_json(dec,{"schema":"eonmedimage.ai.partial-development.v1","class_ids":LABELS,"cases":declarations})
    path=root/"cache"
    r=partial_cache.build(ds,dec,path,max_bytes=1000000,max_case_voxels=1000)
    dump_json(policy,{"training":{"base":{"channels":4,"transfer":{"mode":"scratch"},
       "patch_size":[5,5,5],"patches_per_case":1,"epochs":2,"learning_rate":.01,"mean":0.,"std":10.,
       "seed":2,"foreground_fraction":1.,"max_case_voxels":1000,"dice_weight":1.,"thin_weight":2.,
       "min_positive_train_groups":{k:int(j in (1,3)) for k,j in LABELS.items()}},
       "geometry":{"volume_weight":.01,"interface_weight":.01},
       "augmentation":{"noise_std":.01,"scale_jitter":.02,"shift_std":.01},
       "ema":{"decay":.9,"warmup_epochs":0,"classes":[3],"thresholds":[.51]*6,
              "min_margin":.01,"consistency_weight":.1,"min_positive_groups":1}},
       "execution":{"device":"cpu","world_size":world,"precision":precision,"hard_pool":2,"timeout_s":120},
       "cache":str(path),"cache_sha256":r["cache_sha256"]})
    return ds,dec,policy


def test_mmap_bf16_and_resume(tmp_path):
    torch.set_num_threads(1)
    args=fixture(tmp_path,1,"bf16")
    a=tmp_path/"run"; sha=hpc.create(*args,a)["contract_sha256"]
    assert hpc.run(a,sha,max_epochs=1)["epochs_completed"]==1
    before=digest(a/"epoch-000001/checkpoint.pt")
    hpc.run(a,sha,max_epochs=1)
    result=hpc.verify_final(a,sha)
    assert result["history"][0]["optimizer_updates"]==2
    assert digest(a/"epoch-000001/checkpoint.pt")==before
    assert hpc.status(a,sha)["state"]=="DEVELOPMENT_EXPORT_CHECKED"


def test_real_two_rank_gloo_and_restart(tmp_path):
    args=fixture(tmp_path,2)
    a=tmp_path/"run"; sha=hpc.create(*args,a)["contract_sha256"]
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    argv=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
          "-m","eonmedimage.ai_pipeline.partial_hpc","run",str(a),sha,"--max-epochs","1"]
    for _ in range(2):
        subprocess.run(argv,check=True,timeout=180,env=env)
    result=hpc.verify_final(a,sha)
    assert [r["optimizer_updates"] for r in result["history"]]==[1,1]
    assert [r["informative_rank_patches"] for r in result["history"]]==[2,2]
    assert not (a/"RUNNING.lock").exists()


def test_cache_hash_and_rank_divisibility(tmp_path):
    args=fixture(tmp_path,3)
    with pytest.raises(ValueError,match="divide"):
        hpc.create(*args,tmp_path/"bad")
    doc=json.loads(args[2].read_text())
    doc["execution"]["world_size"]=1
    dump_json(args[2],doc)
    with (tmp_path/"cache/C0/image.npy").open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError,match="identity"):
        hpc.create(*args,tmp_path/"bad2")
