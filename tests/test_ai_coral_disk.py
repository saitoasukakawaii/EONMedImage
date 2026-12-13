import json
import numpy as np
import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import slab_inference,domain_coral,partial_hpc
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume
from test_ai_partial_hpc import fixture


def test_disk_window_batch_padding_and_budget(tmp_path):
    torch.set_num_threads(1)
    class Toy(torch.nn.Module):
        def forward(self,x):
            return torch.cat([-x,x],1)
    raw=np.random.default_rng(2).normal(size=(7,3,9)).astype(np.float32)
    image=ImageVolume(raw,Spatial([3,4,5],[1.,2.,3.],np.diag([-1,1,1])))
    opts=dict(classes=2,roi_size=[4,5,4],mean=0.,std=1.,device="cpu",precision="fp32",
              overlap=.5,batch_windows=3,slab_depth=2,scratch=tmp_path,max_disk_bytes=1000000,
              max_host_bytes=1000000,max_windows=100)
    pred,report=slab_inference.infer(image,Toy(),**opts)
    assert np.array_equal(pred.data,(raw>0).astype(np.uint32))
    assert pred.spatial.same(image.spatial)
    assert report["windows"]>report["batches"]
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError,match="scratch budget"):
        slab_inference.infer(image,Toy(),**{**opts,"max_disk_bytes":1})


def test_disk_window_matches_independent_dense_accumulation(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(1)
    model=torch.nn.Conv3d(1,3,3,padding=1)
    raw=np.random.default_rng(4).normal(size=(6,6,6)).astype(np.float32)
    image=ImageVolume(raw)
    expected=np.zeros((3,6,6,6),np.float32)
    with torch.no_grad():
        for i in (0,2):
            for j in (0,2):
                for k in (0,2):
                    z=model(torch.from_numpy(raw[i:i+4,j:j+4,k:k+4][None,None]))[0].numpy()
                    expected[:,i:i+4,j:j+4,k:k+4]+=z
    out,_=slab_inference.infer(image,model,classes=3,roi_size=[4]*3,mean=0.,std=1.,
               device="cpu",precision="fp32",overlap=.5,batch_windows=1,slab_depth=2,
               scratch=tmp_path,max_disk_bytes=1000000,max_host_bytes=1000000,max_windows=100)
    assert np.array_equal(out.data,expected.argmax(0))


def test_coral_gradient_and_real_target_adaptation(tmp_path):
    torch.set_num_threads(1)
    a=torch.randn(1,4,3,3,3,requires_grad=True)
    b=(torch.randn(1,4,3,3,3)+2).requires_grad_()
    c,m=domain_coral.coral_loss(a,b,max_feature_voxels=8)
    (c+m).backward()
    assert torch.isfinite(a.grad).all() and b.grad.abs().sum()>0
    ds,dec,policy=fixture(tmp_path,1)
    source=tmp_path/"source"
    sha=partial_hpc.create(ds,dec,policy,source)["contract_sha256"]
    partial_hpc.run(source,sha,max_epochs=2)
    target=ImageVolume(np.random.default_rng(5).normal(size=(5,)*3).astype(np.float32)+50.)
    q=tmp_path/"target.npz"; write_volume(target,q)
    target_doc=tmp_path/"target.json"
    dump_json(target_doc,{"schema":"eonmedimage.ai.target-images.v1",
        "cases":[{"id":"T0","group":"Target0","image":q.name,"image_sha256":digest(q)}]})
    spec=tmp_path/"adapt.json"
    doc={"schema":domain_coral.SCHEMA,"source_run":str(source),"source_contract_sha256":sha,
         "source_final_receipt_sha256":digest(source/"final/receipt.json"),
         "target_manifest":str(target_doc),"source_domain":"A","target_domain":"B","device":"cpu",
         "epochs":1,"patches_per_case":1,"learning_rate":.001,"covariance_weight":.1,
         "mean_weight":.1,"max_feature_voxels":32,"seed":4}
    dump_json(spec,doc)
    out=tmp_path/"adapted"; result=domain_coral.train(spec,out)
    assert result["state"]=="ADAPTED_DEVELOPMENT_NOT_TARGET_QUALIFIED"
    assert result["history"][0]["optimizer_updates"]==2
    assert digest(out/"model.pt")==result["assets"]["model.pt"]
    d=json.loads(target_doc.read_text()); d["cases"][0]["group"]="G0"
    dump_json(target_doc,d)
    with pytest.raises(ValueError,match="leakage"):
        domain_coral.train(spec,tmp_path/"leak")
