"""Manufactured seed packaging, descriptor and native HDF5 identity tests."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import active_periodic_seed as seed


def quoted(s):
    return '"'+s.replace("\\","\\\\").replace('"','\\"')+'"'


def descriptor(path,relative="trials/trial-1/checkpoint/generation_1",signature=123):
    f={"cycles":8,"phases":128,"dt_s":.00625,"period_s":.8}
    t=3.2;step=512
    # C++ std::quoted model payload wire format.
    fsi=f'EONFSI 2 1 2 1 2 {step} {t} {f["dt_s"]} 1026 1 {signature} "{relative}" 2 '
    dt=.00625;start=t-dt
    for tag,p in ((1,.4),(2,.2)):
        q=1e-6;vol=dt*q
        fsi+=" ".join(str(x) for x in (step,tag,start,t,dt,p,.01,q,vol,p*vol,.1,.1))+" "
    text=(f"EONCOUPLE 1 {t} 3 3\n"
          '"0D_to_1D" 0.5 2 0 0 1 0\n'
          '"1D_to_3D" 0.4 2 1 1 2 0\n'
          '"3D_to_0D" 0.2 2 2 1 0 1\n'
          +quoted('0D checkpoint "nested"')+"\n"
          +quoted("1D checkpoint\npayload")+"\n"+quoted(fsi)+"\n")
    path.write_text(text)
    return f,t,step,relative


def test_decode_exact_outer_descriptor_and_bad_generation(tmp_path):
    path=tmp_path/"outer.txt"
    f,t,step,rel=descriptor(path)
    sig,p=seed._outer(path,f,1,t,step,rel)
    assert sig==[123] and p==[.5,.4,.2]
    with pytest.raises(ValueError,match="generation"):
        seed._outer(path,f,1,t,step,"trials/trial-2/checkpoint/generation_1")
    text=path.read_text();path.write_text(text.replace('"1D_to_3D" 0.4','"1D_to_3D" 0.41'))
    with pytest.raises(ValueError,match="pressure"):
        seed._outer(path,f,1,t,step,rel)


def test_bind_partition_checkpoint_and_phase_observations(tmp_path,monkeypatch):
    h5py=pytest.importorskip("h5py")
    archive=tmp_path/"archive";(archive/"inputs").mkdir(parents=True);res=archive/"results";res.mkdir()
    work=tmp_path/"work";(work/"partition").mkdir(parents=True)
    last=work/"segments"/"000384-000512";last.mkdir(parents=True)
    f,t,step,rel=descriptor(last/"checkpoint.txt")
    g=work/rel;g.mkdir(parents=True)
    (g/"manifest").write_text(f"EONSim_checkpoint_v3 1 {step} {t} {f['dt_s']}\n")
    points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    monkeypatch.setattr(seed,"joined_reference",lambda root:(points,np.arange(4)))
    ids=np.array([3,1,4,2])
    with h5py.File(work/"partition/rank_0.h5","w") as h:
        h["meta"]=np.array([2,0,1,4,0,4,1])
        h["node_ids"]=ids;h["coordinates"]=points[ids-1].ravel();h["owners"]=np.zeros(4,int)
    physical=np.arange(40,dtype=float).reshape(4,10)/100
    d=np.arange(12,dtype=float).reshape(4,3)/1000
    with h5py.File(g/"state_rank0.h5","w") as h:
        h["metadata"]=np.array([3,0,1,4,0,4,1,123,step],dtype=np.uint64)
        h["clock"]=[t,f["dt_s"]];h["physical"]=physical.ravel();h["solid_displacement"]=d.ravel()
        h["rigid"]=[0.,0.];h["reduced"]=np.arange(12,dtype=float)
    channels={f"3d.node.{gid}.physical.{c}":physical[i,c] for i,gid in enumerate(ids) for c in range(10)}
    channels.update({f"3d.node.{gid}.solid_d.{c}":d[i,c] for i,gid in enumerate(ids) for c in range(3)})
    channels.update({"3d.rigid.0":0.,"3d.rigid.1":0.,"junction.p.0":.5,"junction.p.1":.4,"junction.p.2":.2})
    phase=res/"state_rank0.jsonl"
    phase.write_text(json.dumps({"channels":list(channels)})+"\n"+json.dumps({"phase_index":512,"time_s":t,"values":list(channels.values())})+"\n")
    result=seed._bind_final(archive,work,last,{"global_nodes":4,"ranks":1},f,512,rel)
    assert result["one_period_horizon_available"] and result["remaining_phases"]==512
    with h5py.File(g/"state_rank0.h5","r+") as h:
        h["physical"][0]+=1.
    with pytest.raises(ValueError,match="phase observation"):
        seed._bind_final(archive,work,last,{"global_nodes":4,"ranks":1},f,512,rel)


@pytest.mark.skipif(sys.platform=="win32",reason="native journal lock requires POSIX")
def test_seal_exact_selected_files_and_reject_tampering(tmp_path,monkeypatch):
    import active_evidence_review as evidence
    archive=tmp_path/"archive";archive.mkdir()
    (archive/"manifest.json").write_text("{}")
    work=tmp_path/"live";work.mkdir()
    (work/"identity.json").write_text(json.dumps({"workspace":str(work)}))
    (work/"selected").write_bytes(b"selected original")
    (work/"failed-scratch").write_bytes(b"not accepted")
    # This tests the packaging layer only; the scientific replay is covered
    # by the separate archive/chain tests and HDF5 binding test.
    def inspect(a,w):
        chosen={k:seed.digest(w/k) for k in ("identity.json","selected")}
        return {"test_binding":True},chosen
    monkeypatch.setattr(seed,"inspect",inspect)
    dest=tmp_path/"seed"
    result=seed.seal(archive,work,dest)
    assert result["test_binding"]
    assert not (dest/"journal/failed-scratch").exists()
    assert seed.verify_seed(dest,result["seed_manifest_sha256"])["externally_anchored"]
    (dest/"journal/selected").write_bytes(b"changed")
    with pytest.raises(ValueError,match="byte inventory"):
        seed.verify_seed(dest,result["seed_manifest_sha256"])


@pytest.mark.skipif(sys.platform=="win32",reason="native journal lock requires POSIX")
def test_byte_budget_and_no_unsafe_destinations(tmp_path,monkeypatch):
    archive=tmp_path/"archive";archive.mkdir()
    (archive/"manifest.json").write_text("{}")
    work=tmp_path/"live";work.mkdir()
    (work/"identity.json").write_text(json.dumps({"workspace":str(work)}))
    monkeypatch.setattr(seed,"inspect",lambda a,w:({},{"identity.json":seed.digest(w/"identity.json")}))
    with pytest.raises(ValueError,match="byte budget"):
        seed.seal(archive,work,tmp_path/"seed",1)
    with pytest.raises(ValueError,match="destination"):
        seed.seal(archive,work,work/"nested")
