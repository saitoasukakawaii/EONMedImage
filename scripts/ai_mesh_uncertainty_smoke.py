"""Actual EONMesh protected refinement from a synthetic image uncertainty field."""
import itertools,json,tempfile
from pathlib import Path
import numpy as np
from eonmesh.quality import analyze
from eonmesh.bundle import build
from eonmesh.transform import verify
from eonmedimage.core.image import ImageVolume
from eonmedimage.ai_pipeline.mesh_uncertainty import refine_from_uncertainty

def main():
    n=3; dims=(n+1,)*3
    p=np.indices(dims).reshape(3,-1).T.astype(float)*.001
    origins=np.indices((n,)*3).reshape(3,-1).T
    blocks=[]
    for perm in itertools.permutations(range(3)):
        corners=np.vstack(([0,0,0],np.cumsum(np.eye(3,dtype=int)[list(perm)],axis=0)))
        tet=np.ravel_multi_index((origins[:,None,:]+corners).transpose(2,0,1),dims)
        if np.linalg.det(corners[1:])<0: tet=tet[:,[1,0,2,3]]
        blocks.append(tet)
    t=np.concatenate(blocks); r=np.full(len(t),10)
    a=analyze(p,t,r)
    with tempfile.TemporaryDirectory(prefix="eon-uncertainty-mesh-") as d:
        root=Path(d)
        np.savez(root/"mesh.npz",format=np.array(1),points=p,cells=t,regions=r,
                 exterior_faces=a.faces,exterior_tags=np.full(len(a.faces),3))
        (root/"recipe.json").write_text(json.dumps({"version":1,"units":"m","geometry":{"type":"tet_mesh","path":"mesh.npz"}}))
        source=root/"source"; build(root/"recipe.json",source)
        u=np.ones(dims,np.float32)
        out=root/"refined"
        report=refine_from_uncertainty(source,ImageVolume(u),out,threshold=.5,max_cells=len(t),
                                     settings={"parts":2,"workers":1,"max_edges":12},reviewed=True)
        receipt=verify(source,out)
        assert receipt==report["transform"] and receipt["output_tetrahedra"]>receipt["input_tetrahedra"]
        print(json.dumps({"scope":"actual synthetic uncertainty-marked EONMesh refinement, not anatomical label transport",
            "input_cells":receipt["input_tetrahedra"],"output_cells":receipt["output_tetrahedra"],"operations":len(receipt["operations"]),"passed":True}),flush=True)
if __name__=="__main__": main()
