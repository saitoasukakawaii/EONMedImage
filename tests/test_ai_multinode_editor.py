import numpy as np
import pytest

from eonmedimage.ai_pipeline import multinode_job as mj,review_editor as ed
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.ai_pipeline import ModelSpec,write_evidence
from eonmedimage.exchange.bundle import digest,dump_json


def test_multinode_rank_command_and_resources(tmp_path):
    root=tmp_path/"workspace"; root.mkdir()
    dump_json(root/"contract.json",{"schema":"eonmedimage.ai.partial-hpc.v2",
        "policy":{"execution":{"nodes":2,"ranks_per_node":2,"world_size":4,"device":"cuda"}}})
    spec=tmp_path/"spec.json"
    dump_json(spec,{"schema":mj.SCHEMA,"kind":"hpc2","workspace":str(root),
        "contract_sha256":digest(root/"contract.json"),"partition":"gpu","cpus_per_rank":4,
        "memory_gib_per_node":64,"walltime_minutes":60,"master_port":29501,"max_epochs":2})
    job=tmp_path/"job"; sha=mj.create(spec,job)["plan_sha256"]
    _,p=mj._plan(job,sha)
    s=(job/"submit.sh").read_text()
    assert "#SBATCH --nodes=2" in s and "#SBATCH --gres=gpu:2" in s and "--cpus-per-task=8" in s
    cmd=mj._node_command(p,"node-1",1)
    assert cmd[cmd.index("--node-rank")+1]=="1" and "--max-restarts" in cmd
    with pytest.raises(ValueError): mj._node_command(p,"node-1",2)


def test_physical_brush_replay_reflected_grid(tmp_path):
    image=ImageVolume(np.zeros((7,7,7),np.float32),Spatial([20,30,40],[1.,2.,3.],np.diag([-1,1,1])))
    a=np.zeros(image.shape,np.uint8); a[3,3,3]=1; a[4,3,3]=2
    labels=image.with_data(a,"label")
    root=tmp_path/"original"
    write_evidence(root,image,labels,ModelSpec("fixture","test","1","a"*64,"CT_BODY",(1,2,3),()))
    sha=digest(root/"manifest.json")
    ops=[{"center_lps_mm":image.spatial.world([3,3,3]).tolist(),"radius_mm":1.1,"from":1,"to":3}]
    p=tmp_path/"proposal"; r=ed.publish(root,sha,ops,p,max_voxels=1000,max_changed_voxels=10)
    out,_=ed.verify(root,p,digest(p/"receipt.json"))
    assert out.data[3,3,3]==3 and out.data[4,3,3]==2 and labels.data[3,3,3]==1
    assert r["edits"]["net_changed_voxels"]==1
    assert ed.overlay(image,out,axis=2,index=3,window=[-1,1]).shape==(7,7,3)
    with pytest.raises(ValueError,match="review"):
        ed.accept(root,p,digest(p/"receipt.json"),tmp_path/"review",approved=False)
    assert digest(root/"manifest.json")==sha
