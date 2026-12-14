import json
import numpy as np
import pytest

from eonmedimage.ai_pipeline import int8_reference as q,onnx_parity as op
from eonmedimage.core.image import ImageVolume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume


def test_small_class_failure_despite_high_voxel_agreement():
    a=np.zeros((1,7,5,5,5),np.float32); b=a.copy()
    a[0,3,2,2,2]=4
    ref=np.zeros((5,)*3,np.uint8); ref[2,2,2]=3
    policy={"exhaustive_labels":[3],"min_dice":.5,"max_dice_drop":.1,
            "max_absent_fp_increase":0,"min_label_agreement":.98}
    r=q._score(a,b,ImageVolume(ref,kind="label"),policy,{"patch_size":[5]*3})
    assert r["label_agreement"]>.98 and not r["passed"]
    assert r["classes"]["3"]["dice_drop"]==1.


def test_actual_qdq_calibration_and_reference_replay(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch"); torch.set_num_threads(1)
    pytest.importorskip("onnx")
    ort=pytest.importorskip("onnxruntime")
    from eonmedimage.ai_pipeline import partial_hpc as hpc
    from test_ai_partial_hpc import fixture
    ds,dec,policy=fixture(tmp_path,1)
    source=tmp_path/"source"; sha=hpc.create(ds,dec,policy,source)["contract_sha256"]
    hpc.run(source,sha,max_epochs=2)
    def cohort(name,split,seed):
        image=ImageVolume(np.random.default_rng(seed).normal(size=(5,)*3).astype(np.float32)+10)
        ref=np.zeros(image.shape,np.uint8); ref[1:4,1:4,1:4]=1
        i,r=tmp_path/(name+".npz"),tmp_path/(name+"-ref.npz")
        write_volume(image,i); write_volume(image.with_data(ref,"label"),r)
        manifest=tmp_path/(name+".json")
        dump_json(manifest,{"schema":"eonmedimage.ai.dataset.v1","cases":[{"id":name,"group":name,
            "split":split,"image":i.name,"reference":r.name,"image_sha256":digest(i),"reference_sha256":digest(r)}]})
        return manifest,i
    cal,probe=cohort("Calibration","validation",8)
    test,_=cohort("ExternalTest","test",9)
    ps=tmp_path/"parity-spec.json"
    dump_json(ps,{"schema":op.SCHEMA,"model":{"name":"hpc","run":str(source/"final"),
          "receipt_sha256":digest(source/"final/receipt.json"),"development_manifest":str(ds)},
          "patch_size":[5]*3,"opset":17,"provider":"cpu","device_id":0,"allow_cpu_nodes":False,
          "trt_fp16":False,"threads":1,"probes":{"P0":{"path":str(probe),"sha256":digest(probe)}},
          "max_logit_bytes":100000,"atol":.0001,"rtol":.0001,"min_label_agreement":.99})
    parity=tmp_path/"parity"; r=op.run(ps,parity); assert r["parity"]["passed"]
    spec=tmp_path/"int8-spec.json"
    d={"schema":q.SCHEMA,"parity_spec":str(ps),"parity_run":str(parity),"parity_sha256":r["receipt_sha256"],
       "calibration_manifest":str(cal),"test_manifest":str(test),"exhaustive_labels":[1],
       "min_positive_groups":1,"min_dice":0.,"max_dice_drop":1.,"max_absent_fp_increase":0,
       "min_label_agreement":0.,"max_logit_bytes":100000,"threads":1}
    dump_json(spec,d)
    out=tmp_path/"quant"; result=q.run(spec,out)
    assert result["graph"]["qdq_int8_weight_convolutions"]>0
    assert result["reference_scores"]["passed"]
    assert result["providers"]["int8"]["CPUExecutionProvider"]>0
    monkeypatch.setattr(ort,"InferenceSession",lambda *a,**k:pytest.fail("verification must not infer"))
    assert q.verify(spec,out,result["receipt_sha256"])==result
    data=json.loads(test.read_text()); data["cases"][0]["group"]="Calibration"; dump_json(test,data)
    with pytest.raises(ValueError,match="group leakage"):
        q.verify(spec,out,result["receipt_sha256"])
