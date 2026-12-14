import json
import subprocess

import pytest

from eonmedimage.ai_pipeline import local_study_jobs as j,research_freeze as rf
from eonmedimage.exchange.bundle import digest,dump_json


def test_dependency_order_and_cycle():
    assert j._order({"c":{"depends":["b"]},"a":{"depends":[]},"b":{"depends":["a"]}})==["a","b","c"]
    with pytest.raises(ValueError,match="cyclic"):
        j._order({"a":{"depends":["b"]},"b":{"depends":["a"]}})


def test_inference_job_reuses_checked_artifact(tmp_path,monkeypatch):
    req=tmp_path/"request.json"; dump_json(req,{"device":"cpu"})
    out=tmp_path/"output"
    task={"kind":"inference","depends":[],"resources":{"partition":"cpu","cpus_per_rank":1,
          "memory_gib":4,"gpus":0,"walltime_minutes":10},
          "inputs":{"request":str(req),"request_sha256":digest(req)},"output":str(out)}
    spec=tmp_path/"spec.json"
    dump_json(spec,{"schema":j.SCHEMA,"tasks":{"one":task}})
    root=tmp_path/"jobs"; sha=j.create(spec,root)["plan_sha256"]
    assert j.status(root,sha)["tasks"]["one"]["state"]=="READY"
    from eonmedimage.ai_pipeline import local_inference
    calls=[]
    def run(request,output):
        calls.append(1); output.mkdir(); dump_json(output/"manifest.json",{"fixture":True})
    def check(request,output,sha):
        assert sha==digest(output/"manifest.json")
        return {"structural_gate_passed":True,"evidence_sha256":sha}
    monkeypatch.setattr(local_inference,"run",run); monkeypatch.setattr(local_inference,"check",check)
    a=j.run(root,sha,"one")
    assert a["state"]=="COMPLETE" and j.run(root,sha,"one")==a and calls==[1]
    assert j.status(root,sha)["all_complete"]
    (root/"one.sh").write_text("tampered")
    with pytest.raises(ValueError,match="script"):
        j.status(root,sha)


def test_git_pin_rejects_dirty_checkout(tmp_path):
    subprocess.run(["git","init","-q",str(tmp_path)],check=True)
    subprocess.run(["git","-C",str(tmp_path),"config","user.email","fixture@example.invalid"],check=True)
    subprocess.run(["git","-C",str(tmp_path),"config","user.name","Fixture"],check=True)
    (tmp_path/"source.txt").write_text("fixture")
    subprocess.run(["git","-C",str(tmp_path),"add","source.txt"],check=True)
    subprocess.run(["git","-C",str(tmp_path),"commit","-qm","fixture"],check=True)
    sha=subprocess.check_output(["git","-C",str(tmp_path),"rev-parse","HEAD"],text=True).strip()
    entry={"checkout":str(tmp_path),"commit":sha}
    assert rf._git(entry)==tmp_path.resolve()
    (tmp_path/"source.txt").write_text("modified")
    with pytest.raises(ValueError,match="dirty"):
        rf._git(entry)
