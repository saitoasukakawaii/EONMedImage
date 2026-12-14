"""Static INT8 QDQ calibration with independent, exhaustive patch references.

CPU ORT evaluation of an explicit QDQ graph, not a claim of TensorRT
INT8 kernel execution. No test images are supplied to the calibrator.
"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume
from .contracts import fingerprint,numeric_image_fingerprint
from .dataset import load_manifest
from . import onnx_parity as op

SCHEMA="eonmedimage.ai.int8-reference.v1"


def _image(case,shape=None):
    if digest(case.image)!=case.image_sha256:
        raise ValueError("image bytes changed")
    image=read_volume(case.image)
    if image.kind!="intensity" or shape is not None and image.shape!=tuple(shape):
        raise ValueError("exact static intensity patch required")
    return image


def _prepare(spec):
    sha=digest(spec); d=op._read(spec)
    keys={"schema","parity_spec","parity_run","parity_sha256","calibration_manifest",
          "test_manifest","exhaustive_labels","min_positive_groups","min_dice",
          "max_dice_drop","max_absent_fp_increase","min_label_agreement","max_logit_bytes","threads"}
    if (not isinstance(d,dict) or set(d)!=keys or d["schema"]!=SCHEMA
            or not isinstance(d["exhaustive_labels"],list) or not d["exhaustive_labels"]
            or any(type(k) is not int or not 1<=k<=6 for k in d["exhaustive_labels"])
            or len(set(d["exhaustive_labels"]))!=len(d["exhaustive_labels"])
            or any(type(d[k]) not in (int,float) or not math.isfinite(d[k]) or not 0<=d[k]<=1
                   for k in ("min_dice","max_dice_drop","min_label_agreement"))
            or type(d["min_positive_groups"]) is not int or d["min_positive_groups"]<1
            or type(d["max_absent_fp_increase"]) is not int or d["max_absent_fp_increase"]<0
            or type(d["max_logit_bytes"]) is not int or d["max_logit_bytes"]<1
            or type(d["threads"]) is not int or not 1<=d["threads"]<=128):
        raise ValueError("explicit INT8 calibration/reference policy required")
    p,training,model,contract=op._prepare(d["parity_spec"])
    parity=op.verify(d["parity_spec"],d["parity_run"],d["parity_sha256"])
    if p["provider"]!="cpu" or parity["parity"]["passed"] is not True:
        raise ValueError("successful FP32 CPU ONNX parity required")
    paths={"calibration":d["calibration_manifest"],"test":d["test_manifest"],
           "development":p["model"]["development_manifest"]}
    hashes={k:digest(v) for k,v in paths.items()}
    cal=load_manifest(paths["calibration"],verify=False)
    test=load_manifest(paths["test"],verify=False)
    dev=load_manifest(paths["development"],verify=False)
    if (any(c.split not in ("train","validation") for c in (*cal,*dev))
            or any(c.split!="test" for c in test)):
        raise ValueError("development-only calibration and separate test-only manifest required")
    if {c.group for c in test}&{c.group for c in (*cal,*dev)}:
        raise ValueError("patient-group leakage into test")
    if len(cal)>128 or len(test)>256 or 2*4*7*math.prod(p["patch_size"])*len(test)>d["max_logit_bytes"]:
        raise ValueError("calibration/test or raw logit budget exceeded")
    dev_numeric={numeric_image_fingerprint(_image(c)) for c in dev}
    cal_numeric=set(); cal_fingerprints=set()
    for c in cal:
        im=_image(c,p["patch_size"]); key=numeric_image_fingerprint(im)
        if key in cal_numeric: raise ValueError("duplicate calibration image content")
        cal_numeric.add(key); cal_fingerprints.add(fingerprint(im))
    # Parity probe inputs must also be from the declared development
    # calibration pool; no unbound probes previously tuned on test.
    if not set(contract["probe_fingerprints"].values())<=cal_fingerprints:
        raise ValueError("FP32 parity probes must belong to the calibration manifest")
    test_numeric=set()
    for c in test:
        key=numeric_image_fingerprint(_image(c,p["patch_size"]))
        if key in dev_numeric or key in cal_numeric or key in test_numeric:
            raise ValueError("numeric image leakage into test or duplicate test image")
        test_numeric.add(key)
    if digest(spec)!=sha or hashes!={k:digest(v) for k,v in paths.items()}:
        raise ValueError("frozen inputs changed")
    binding={"spec_sha256":sha,"manifest_sha256":hashes,"parity_sha256":d["parity_sha256"],
             "fp32_onnx_sha256":parity["assets"]["model.onnx"],"model":model.to_dict(),
             "calibration_groups":len({c.group for c in cal}),"test_groups":len({c.group for c in test}),
             "code_sha256":{k:digest(Path(__file__).parent/k) for k in (
                 "int8_reference.py","onnx_parity.py","dataset.py","contracts.py")}}
    return d,p,training,cal,test,binding


def _normalized(case,p,training):
    im=_image(case,p["patch_size"])
    policy=training["policy"]
    x=((im.data.astype(np.float64)-policy["mean"])/policy["std"]).astype(np.float32)[None,None]
    if not np.isfinite(x).all(): raise ValueError("nonfinite normalized patch")
    return x


def _graph(path,p):
    import onnx
    op._onnx_check(path,p["patch_size"],p["opset"])
    graph=onnx.load(str(path),load_external_data=False).graph
    init={v.name:v.data_type for v in graph.initializer}
    producers={out:n for n in graph.node for out in n.output}
    conv=0; qconv=0
    for node in graph.node:
        if node.op_type!="Conv": continue
        conv+=1
        a=producers.get(node.input[0]); w=producers.get(node.input[1])
        if (a is not None and w is not None and a.op_type==w.op_type=="DequantizeLinear"
                and init.get(w.input[0])==onnx.TensorProto.INT8):
            qconv+=1
    q=sum(n.op_type=="QuantizeLinear" for n in graph.node)
    dq=sum(n.op_type=="DequantizeLinear" for n in graph.node)
    if not qconv or not q or not dq:
        raise ValueError("no actual static INT8 QDQ convolution found")
    return {"convolutions":conv,"qdq_int8_weight_convolutions":qconv,
            "quantize_nodes":q,"dequantize_nodes":dq}


def _score(a,b,ref,d,p):
    shape=(1,7,*p["patch_size"])
    if (a.shape!=shape or b.shape!=shape or a.dtype!=np.float32 or b.dtype!=np.float32
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("finite static logits required")
    if not set(map(int,np.unique(ref.data)))<=set(range(7)):
        raise ValueError("reference label vocabulary differs")
    fp=a.argmax(1)[0]; quant=b.argmax(1)[0]; rows={}
    def dice(mask,truth):
        n=int(mask.sum())+int(truth.sum())
        return 2*int(np.count_nonzero(mask&truth))/n if n else None
    for k in d["exhaustive_labels"]:
        truth=ref.data==k; x=fp==k; y=quant==k
        n=int(truth.sum()); da=dice(x,truth); db=dice(y,truth)
        fp_a=int(np.count_nonzero(x&~truth)); fp_b=int(np.count_nonzero(y&~truth))
        passed=(db>=d["min_dice"] and da-db<=d["max_dice_drop"]) if n else (
            fp_b-fp_a<=d["max_absent_fp_increase"])
        rows[str(k)]={"reference_voxels":n,"fp32_dice":da,"int8_dice":db,
                      "dice_drop":da-db if da is not None and db is not None else None,
                      "fp32_false_positive_voxels":fp_a,"int8_false_positive_voxels":fp_b,"passed":bool(passed)}
    agreement=float(np.mean(fp==quant))
    return {"label_agreement":agreement,"max_abs_logit_error":float(np.max(np.abs(a.astype(float)-b.astype(float)))),
            "classes":rows,"passed":agreement>=d["min_label_agreement"] and all(v["passed"] for v in rows.values())}


def _score_all(root,d,p,test):
    rows=[]; positive={str(k):set() for k in d["exhaustive_labels"]}
    for c in test:
        # Only scoring reads test labels. Calibration and session
        # inference receive intensity arrays alone.
        _,ref=c.load()
        a=np.load(root/"logits"/(c.id+"-fp32.npy"),allow_pickle=False)
        b=np.load(root/"logits"/(c.id+"-int8.npy"),allow_pickle=False)
        row=_score(a,b,ref,d,p)
        for k,v in row["classes"].items():
            if v["reference_voxels"]: positive[k].add(c.group)
        rows.append({"case":c.id,"group":c.group,**row})
    coverage={k:len(v) for k,v in positive.items()}
    return {"cases":rows,"positive_group_coverage":coverage,
            "passed":all(r["passed"] for r in rows) and all(n>=d["min_positive_groups"] for n in coverage.values())}


def _assets(root,test):
    expected={"model.int8.onnx","fp32-profile.json","int8-profile.json"}
    for c in test: expected|={f"logits/{c.id}-fp32.npy",f"logits/{c.id}-int8.npy"}
    if any(f.is_symlink() for f in root.rglob("*")):
        raise ValueError("unsafe INT8 artifact path")
    actual={f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}-{"receipt.json"}
    if actual!=expected: raise ValueError("INT8 artifact set differs")
    return {k:digest(root/k) for k in sorted(expected)}


def _profiles(root,p):
    return {k:op._provider_counts(op._read(root/(k+"-profile.json")),p) for k in ("fp32","int8")}


def run(spec,destination):
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader,CalibrationMethod,QuantFormat,QuantType,quantize_static)
    d,p,training,cal,test,binding=_prepare(spec)
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True)
    fp32=Path(d["parity_run"])/"model.onnx"
    class Reader(CalibrationDataReader):
        def __init__(self): self.rewind()
        def rewind(self): self.items=iter(cal)
        def get_next(self):
            c=next(self.items,None)
            return None if c is None else {"image":_normalized(c,p,training)}
    with tempfile.TemporaryDirectory(prefix=".int8-study-",dir=root.parent) as tmp:
        tmp=Path(tmp); stage=tmp/"run"; stage.mkdir(); (stage/"logits").mkdir()
        quant=stage/"model.int8.onnx"
        quantize_static(str(fp32),str(quant),Reader(),quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax,per_channel=True,
                        op_types_to_quantize=["Conv"],extra_options={"ActivationSymmetric":True,"WeightSymmetric":True})
        graph=_graph(quant,p)
        timing={}
        for name,path in (("fp32",fp32),("int8",quant)):
            so=ort.SessionOptions(); so.intra_op_num_threads=d["threads"]; so.inter_op_num_threads=1
            so.enable_profiling=True; so.profile_file_prefix=str(tmp/name)
            session=ort.InferenceSession(str(path),sess_options=so,providers=["CPUExecutionProvider"])
            session.disable_fallback()
            elapsed=0.
            try:
                # Warmup uses calibration data, never a test reference.
                session.run(["logits"],{"image":_normalized(cal[0],p,training)})
                for c in test:
                    x=_normalized(c,p,training)
                    start=time.perf_counter()
                    z=session.run(["logits"],{"image":x})[0]
                    elapsed+=time.perf_counter()-start
                    if z.shape!=(1,7,*p["patch_size"]) or z.dtype!=np.float32 or not np.isfinite(z).all():
                        raise ValueError("invalid session output")
                    np.save(stage/"logits"/(c.id+"-"+name+".npy"),z,allow_pickle=False)
            finally:
                profile=Path(session.end_profiling())
            trace=op._read(profile)
            dump_json(stage/(name+"-profile.json"),[{"cat":"Node","args":{"provider":e["args"]["provider"]}}
                    for e in trace if e.get("cat")=="Node" and e.get("args",{}).get("provider")])
            timing[name]={"test_inference_seconds":elapsed,"test_cases":len(test)}
            del session
        scored=_score_all(stage,d,p,test)
        result={"schema":SCHEMA+".receipt","binding":binding,"graph":graph,"providers":_profiles(stage,p),
                "runtime":{"onnxruntime":ort.__version__},"timing":timing,"reference_scores":scored,
                "assets":_assets(stage,test),
                "scope":"static QDQ CPU patch reference comparison; no TensorRT INT8 kernel, whole-volume or clinical claim"}
        if _prepare(spec)[5]!=binding or digest(fp32)!=binding["fp32_onnx_sha256"]:
            raise ValueError("frozen calibration or source changed")
        dump_json(stage/"receipt.json",result)
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    return {"receipt_sha256":digest(root/"receipt.json"),**result}


def verify(spec,root,sha):
    d,p,_,_,test,binding=_prepare(spec); root=Path(root)
    if root.is_symlink() or digest(root/"receipt.json")!=sha: raise ValueError("pinned INT8 receipt differs")
    r=op._read(root/"receipt.json")
    if (r["schema"]!=SCHEMA+".receipt" or r["binding"]!=binding or r["assets"]!=_assets(root,test)
            or r["graph"]!=_graph(root/"model.int8.onnx",p) or r["providers"]!=_profiles(root,p)
            or r["reference_scores"]!=_score_all(root,d,p,test)):
        raise ValueError("independent INT8 evidence replay differs")
    return {"receipt_sha256":sha,**r}


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__); sub=q.add_subparsers(dest="command",required=True)
    a=sub.add_parser("run"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("verify"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("sha256")
    a=q.parse_args(argv)
    r=run(a.spec,a.output) if a.command=="run" else verify(a.spec,a.output,a.sha256)
    print(json.dumps(r,allow_nan=False))
    return 0 if r["reference_scores"]["passed"] else 2


if __name__=="__main__": raise SystemExit(main())
