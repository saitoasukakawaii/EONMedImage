import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline import ModelSpec,write_evidence
from eonmedimage.ai_pipeline.generalization import evaluate_sites


def test_failed_site_cases_retained_and_group_weighted(tmp_path):
    cohort=tmp_path/"cohort"; cohort.mkdir()
    rows=[]; sites={}
    model=ModelSpec("fixture","synthetic","1","a"*64,"CT_BODY",(1,),(1,))
    for i,split in enumerate(("train","test","test","test")):
        a=np.zeros((5,5,5),np.uint8); a[1:4,1:4,1:4]=1
        image=ImageVolume(a.astype(float)*100+i)
        ref=image.with_data(a,"label")
        p=tmp_path/f"i{i}.npz"; q=tmp_path/f"r{i}.npz"
        write_volume(image,p); write_volume(ref,q)
        case=f"C{i}"
        rows.append({"id":case,"group":("Dev" if i==0 else "G1" if i<3 else "G2"),
                     "split":split,"image":p.name,"reference":q.name,
                     "image_sha256":digest(p),"reference_sha256":digest(q)})
        sites[case]={"site":"A" if i==0 else "B","scanner":"X" if i==0 else "Y"}
        if i:
            pred=ref if i!=2 else ref.with_data(np.zeros(a.shape,np.uint8))
            write_evidence(cohort/case,image,pred,model,ground_truth=ref,min_dice=.8,configuration={})
    dataset=tmp_path/"data.json"; metadata=tmp_path/"sites.json"
    dump_json(dataset,{"schema":"eonmedimage.ai.dataset.v1","cases":rows}); dump_json(metadata,sites)
    r=evaluate_sites(dataset,metadata,cohort,min_groups_per_stratum=2,min_mean_dice=.5)
    assert not r["passed"]
    assert all(s["class_mean_dice"]["1"]==.75 and s["case_gate_failed"]==["C2"]
               and s["groups"]==2 and s["cases"]==3 for s in r["strata"])
    import shutil
    shutil.rmtree(cohort/"C2")
    r=evaluate_sites(dataset,metadata,cohort,min_groups_per_stratum=2,min_mean_dice=.5)
    assert all(s["class_mean_dice"]["1"] is None and s["missing_cases"]==["C2"] for s in r["strata"])


def test_physical_geometry_proxies_and_unknown_mask():
    torch=pytest.importorskip("torch")
    from eonmedimage.ai_pipeline.geometry_loss import geometry_terms,geometry_partial_loss
    y=torch.zeros(1,3,3,3,dtype=torch.long); y[:,1,1,1]=1
    ex=torch.tensor([[True,True,False]])
    z=(torch.nn.functional.one_hot(y,3).movedim(-1,1).float()*40-20).requires_grad_()
    v,a,n=geometry_terms(z,y,ex,[[1.,2.,3.]])
    assert n==1 and float(v)<1e-10 and float(a)<1e-10
    noisy=torch.zeros_like(z,requires_grad=True)
    loss,report=geometry_partial_loss(noisy,y,ex,[[1.,2.,3.]],volume_weight=.5,
                                      interface_weight=.5,dice_weight=0.)
    loss.backward()
    assert torch.isfinite(noisy.grad).all() and report["exhaustive_sample_class_pairs"]==1
    unknown=torch.tensor([[True,False,False]])
    v,a,n=geometry_terms(noisy,y,unknown,[[1.,2.,3.]])
    assert n==0 and float(v)==float(a)==0.
