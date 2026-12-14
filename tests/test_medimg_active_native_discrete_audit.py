"""Manufactured raw native operands: no production kernel or native solve."""
import copy
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from active_native_discrete_audit import audit_action,audit_power,EPSILON


def example():
    # Two tetrahedra share the face (1,2,3). Fix x of node 1 on both
    # traces. Map every independent row explicitly, including pressure.
    points=np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.],[0.,0.,0.],[0.,1.,1.]])
    fluid=np.array([[1,2,3,4]])
    solid=np.array([[1,2,3,5]])
    fixed={(1,0)}
    dt=.125
    maps=[];rows=[];structure=[];terms=[]
    keys={}
    for n in range(1,6):
        for c in range(10):
            if c>=7:
                k=(n,c) if n!=4 and (n,c-7) not in fixed else None
            elif n==5:
                k=None
            elif n<=3 and c<3:
                k=(n,c+7) if (n,c) not in fixed else None
            elif n<=3 and c>=4:
                k=(n,c+3) if (n,c-4) not in fixed else None
            else:
                k=(n,c)
            trace=n<=3 and 4<=c<7
            col=keys.setdefault(k,len(keys)) if k is not None else -1
            maps.append(dict(node=n,component=c,column=col,test_row=-1 if trace else col,
                             trial_weight=(0. if col<0 else dt if trace else 1.)))
    lookup={(r["node"],r["component"]):r["test_row"] for r in maps}
    counts={}
    for e,cell,start,width in [(1,fluid[0],0,7),(2,solid[0],7,3)]:
        for a,n in enumerate(cell):
            for c in range(width):
                i=lookup[n,start+c]
                if i>=0:
                    terms.append(dict(cell=e,slot=a*width+c,global_row=i,weight=1.))
                    counts[i]=counts.get(i,0)+1
    for k,i in keys.items():
        n,c=k;x=points[n-1]
        q=(0.,-x[2],x[1])[c-7] if c>=7 else 0.
        if c>=7:
            structure.append(dict(global_row=i,node=n,component=c-7,x=x[0],y=x[1],z=x[2]))
        jv=(i+1)/10.
        rows.append(dict(global_row=i,state=0.,direction=q,matrixfree=jv,assembled=jv,central=jv))
    for t in terms:
        i=t["global_row"]
        jv=(i+1)/10./counts[i]
        t.update(r_plus=EPSILON*jv,r_minus=-EPSILON*jv,element_jv=jv)
    return dict(rows=rows,maps=maps,structure=structure,terms=terms),points,fluid,solid,fixed,dt


def test_action_reassembles_and_rejects_changed_operands():
    s,p,f,t,fixed,dt=example()
    out=audit_action([s],p,f,t,fixed,fixed,dt,np.zeros((len(p),10)))
    assert out["passed"]
    assert out["central_relative_error"]<1e-14
    tamper=copy.deepcopy(s);tamper["terms"][0]["r_plus"]+=1.
    with pytest.raises(ValueError,match="raw element"):
        audit_action([tamper],p,f,t,fixed,fixed,dt)
    tamper=copy.deepcopy(s);tamper["terms"].pop()
    with pytest.raises(ValueError,match="element test operands"):
        audit_action([tamper],p,f,t,fixed,fixed,dt)
    tamper=copy.deepcopy(s);tamper["maps"][0]["column"]=0
    with pytest.raises(ValueError,match="fixed DOF"):
        audit_action([tamper],p,f,t,fixed,fixed,dt)


def test_action_retains_negative_result_and_rejects_wrong_direction():
    s,p,f,t,fixed,dt=example()
    s["rows"][0]["matrixfree"]+=1.
    assert not audit_action([s],p,f,t,fixed,fixed,dt)["passed"]
    s["rows"][0]["direction"]+=1.
    with pytest.raises(ValueError,match="wrong axial"):
        audit_action([s],p,f,t,fixed,fixed,dt)


def power_example():
    _,p,f,t,fixed,dt=example()
    physical=np.zeros((len(p),10))
    physical[0,2]=physical[0,9]=2.
    power=[]
    for e in (1,2):
        for n in (1,2,3):
            for c in range(3):
                fr=-3. if (e,n,c)==(1,1,2) else 0.
                sr=3. if (e,n,c)==(2,1,2) else 0.
                v=physical[n-1,c]
                power.append(dict(source="cell",entity=e,node=n,component=c,velocity=v,
                                  fluid_residual=fr,solid_residual=sr,fluid_term=-fr*v,solid_term=sr*v))
    sums=[dict(step=1,time=dt,accepted_dt=dt,evaluation_time=dt,rank=0,ranks=1,
               side=side,count=len(power),local_fp64=6.,local_compensated=6.,abs_sum=6.,mpi_fp64=6.,mpi_net_fp64=0.)
          for side in ("fluid","solid")]
    return dict(power=power,sums=sums),p,f,t,physical,fixed,dt


def test_signed_power_and_moment_reassembly():
    s,p,f,t,u,fixed,dt=power_example()
    out=audit_power([s],p,f,t,u,fixed,dt)
    np.testing.assert_allclose(out["fluid_on_solid_weak_moment_nm"],[3.,0.,0.])
    np.testing.assert_allclose(out["solid_required_weak_moment_nm"],[3.,0.,0.])
    assert out["power_difference_w"]==0.
    assert out["free_interface_residual_l2_n"]==0.
    s["power"][2]["fluid_term"]=-6.
    with pytest.raises(ValueError,match="sign/product"):
        audit_power([s],p,f,t,u,fixed,dt)


def test_power_receipt_and_coverage_cannot_replace_raw_operands():
    s,p,f,t,u,fixed,dt=power_example()
    s["sums"][0]["mpi_fp64"]=7.
    with pytest.raises(ValueError,match="global power"):
        audit_power([s],p,f,t,u,fixed,dt)
    s,p,f,t,u,fixed,dt=power_example()
    s["power"].pop()
    for row in s["sums"]:
        row["count"]-=1
    with pytest.raises(ValueError,match="coverage"):
        audit_power([s],p,f,t,u,fixed,dt)
