import json
import numpy as np
import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import onnx_parity as op
from eonmedimage.exchange.bundle import digest,dump_json


def test_provider_profile_rejects_unexecuted_and_unapproved():
    d={"provider":"tensorrt","device_id":0,"allow_cpu_nodes":False,"trt_fp16":True}
    def event(name):
        return {"cat":"Node","args":{"provider":name}}
    with pytest.raises(ValueError,match="did not execute"):
        op._provider_counts([event("CUDAExecutionProvider")],d)
    with pytest.raises(ValueError,match="fallback"):
        op._provider_counts([event("TensorrtExecutionProvider"),event("CPUExecutionProvider")],d)
    r=op._provider_counts([event("TensorrtExecutionProvider"),event("CUDAExecutionProvider")],d)
    assert r=={"CUDAExecutionProvider":1,"TensorrtExecutionProvider":1}


def test_actual_onnx_cpu_export_and_no_inference_replay(tmp_path,monkeypatch):
    pytest.importorskip("onnx")
    ort=pytest.importorskip("onnxruntime")
    torch.set_num_threads(1)
    from eonmedimage.ai_pipeline import partial_hpc as hpc
    from test_ai_partial_hpc import fixture
    from eonmedimage.core.image import ImageVolume
    from eonmedimage.io.volume import write_volume
    ds,dec,policy=fixture(tmp_path,1)
    source=tmp_path/"source"; sha=hpc.create(ds,dec,policy,source)["contract_sha256"]
    hpc.run(source,sha,max_epochs=2)
    probe=tmp_path/"probe.npz"
    write_volume(ImageVolume(np.random.default_rng(3).normal(size=(5,)*3).astype(np.float32)),probe)
    spec=tmp_path/"onnx.json"
    dump_json(spec,{"schema":op.SCHEMA,
          "model":{"name":"hpc","run":str(source/"final"),"receipt_sha256":digest(source/"final/receipt.json"),
                   "development_manifest":str(ds)},
          "patch_size":[5]*3,"opset":17,"provider":"cpu","device_id":0,"allow_cpu_nodes":False,
          "trt_fp16":False,"threads":1,"probes":{"P0":{"path":str(probe),"sha256":digest(probe)}},
          "max_logit_bytes":100000,"atol":.0001,"rtol":.0001,"min_label_agreement":.99})
    out=tmp_path/"parity"; r=op.run(spec,out)
    assert r["parity"]["passed"] and r["parity"]["provider_node_events"]["CPUExecutionProvider"]>0
    def never(*args,**kwargs):
        raise AssertionError("audit must not start ORT inference")
    monkeypatch.setattr(ort,"InferenceSession",never)
    assert op.verify(spec,out,r["receipt_sha256"])==r
    with (out/"probes/P0-ort.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError,match="assets"):
        op.verify(spec,out,r["receipt_sha256"])
