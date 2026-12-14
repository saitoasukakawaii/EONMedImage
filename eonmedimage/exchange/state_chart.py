"""Independent conforming Tet4 BE *kinematic* restart chart.

A Newton unknown vector is not an independent dynamical state. Pressure
and the history variables of the other domains are deliberately frozen.
Velocity and geometry charts below are independent reference diagnostics,
not a native DAE projection or a checkpoint writer.
"""
from dataclasses import dataclass

import numpy as np

MAX_NODES = 512
MAX_CELLS = 8192
MAX_MATRIX_ENTRIES = 8_000_000


def _points(x):
    p=np.asarray(x,float)
    if p.ndim!=2 or p.shape[1]!=3 or not 4<=len(p)<=MAX_NODES or not np.isfinite(p).all():
        raise ValueError("bounded finite reference node array required")
    return p


def _cells(c,n,width):
    x=np.asarray(c)
    if (x.ndim!=2 or x.shape[1]!=width or x.dtype.kind not in "iu"
        or not 1<=len(x)<=MAX_CELLS or x.min()<0 or x.max()>=n
        or any(len(set(t))!=width for t in x)
        or len({tuple(sorted(t)) for t in x})!=len(x)):
        raise ValueError("invalid bounded mesh connectivity")
    return x.astype(int,copy=True)


def _fixed(f,ids):
    a=set(f)
    if any(type(n) not in (int,np.int32,np.int64) or n not in ids or c not in (0,1,2) for n,c in a):
        raise ValueError("invalid prescribed displacement component")
    return a


def _vector(x,n):
    a=np.asarray(x,float)
    if a.shape!=(n,) or not np.isfinite(a).all():
        raise ValueError("finite chart vector with fixed dimension required")
    return a


def _field(x,n):
    a=np.asarray(x,float)
    if a.shape!=(n,3) or not np.isfinite(a).all():
        raise ValueError("finite complete nodal field required")
    return a


def _make_index(keys):
    names=sorted({k for row in keys for k in row if k is not None})
    by={k:i for i,k in enumerate(names)}
    return tuple(names),np.array([[by.get(k,-1) for k in row] for row in keys],int)


def expand(index,vector):
    i=np.asarray(index)
    v=np.asarray(vector,float)
    if i.dtype.kind not in "iu" or v.ndim!=1 or not np.isfinite(v).all() or np.any(i< -1) or np.any(i>=len(v)):
        raise ValueError("invalid chart scatter")
    out=np.zeros(i.shape,float);mask=i>=0
    out[mask]=v[i[mask]]
    return out


def gather_aliases(n,fields):
    """No averaging of inconsistent aliases or silently changed fixed slots."""
    out=np.zeros(n);seen=np.zeros(n,bool)
    for index,value in fields:
        index=np.asarray(index);value=np.asarray(value,float)
        if (index.shape!=value.shape or index.dtype.kind not in "iu" or
            not np.isfinite(value).all() or np.any(index< -1) or np.any(index>=n)):
            raise ValueError("invalid field for chart gather")
        for i,v in zip(index.ravel(),value.ravel()):
            if i<0:
                if v!=0.:raise ValueError("prescribed or inactive field must be zero")
            else:
                if seen[i] and out[i]!=v:raise ValueError("inconsistent shared field")
                out[i]=v;seen[i]=True
    if not seen.all():raise ValueError("incomplete independent chart coordinates")
    return out


def tet_data(points,cells):
    a=points[cells]
    E=(a[:,1:]-a[:,:1]).transpose(0,2,1)
    scale=np.linalg.norm(E,axis=(1,2))
    det=np.linalg.det(E)
    if np.any(scale<=0) or np.any(abs(det)<=1e-12*scale**3):
        raise ValueError("degenerate tetrahedron")
    grad=np.linalg.inv(E)
    grad=np.concatenate((-grad.sum(axis=1,keepdims=True),grad),axis=1)
    return det,grad


def _cell_constraint(index,cells,grad,n):
    if len(cells)*max(n,1)>MAX_MATRIX_ENTRIES:
        raise ValueError("dense kinematic constraint budget exceeded")
    A=np.zeros((len(cells),n))
    for i,(ids,g) in enumerate(zip(cells,grad)):
        j=index[ids].ravel();v=g.ravel();active=j>=0
        np.add.at(A[i],j[active],v[active])
    return A


@dataclass(frozen=True)
class Nullspace:
    matrix: np.ndarray
    basis: np.ndarray
    rank: int
    singular_values: np.ndarray
    threshold: float

    def project(self,x):
        v=_vector(x,self.basis.shape[0])
        return self.basis@(self.basis.T@v)

    def audit_direction(self,x,tol=1e-10):
        """Separate raw direction membership from the strict projected candidate.

        A nonzero projection is not evidence that the original direction
        was admissible. Keep both residuals and never relax the constraints.
        """
        if not np.isfinite(tol) or not 0<tol<=1e-10:
            raise ValueError("strict direction tolerance required")
        raw=_vector(x,self.basis.shape[0])
        raw_norm=float(np.linalg.norm(raw))
        if raw_norm<=0 or not np.isfinite(raw_norm):
            raise ValueError("empty reviewed velocity direction")
        raw=raw/raw_norm
        projected=self.project(raw)
        retained=float(np.linalg.norm(projected))
        if not np.isfinite(retained) or retained<=tol:
            raise ValueError("reviewed direction has no usable strict projection")
        direction=projected/retained
        error=float(np.linalg.norm(projected-raw))
        raw_residual=float(np.linalg.norm(self.matrix@raw))
        strict_residual=float(np.linalg.norm(self.matrix@direction))
        idempotence=float(np.linalg.norm(self.project(direction)-direction))
        if not all(np.isfinite(x) for x in (error,raw_residual,strict_residual,idempotence)):
            raise ValueError("nonfinite direction audit")
        if strict_residual>tol or idempotence>tol:
            raise ValueError("projected direction fails strict kinematic constraints")
        raw_pass=error<=tol and raw_residual<=tol
        return raw,direction,{"relative_projection_residual":error,
            "normalized_constraint_residual":raw_residual,
            "raw_strict_chart_member":raw_pass,
            "state":"RAW_STRICT_MEMBER" if raw_pass else "RAW_OUTSIDE_STRICT_CHART",
            "projected_normalized_constraint_residual":strict_residual,
            "projected_idempotence_residual":idempotence,
            "retained_projection_norm":retained,
            "strict_tolerance":tol}

    def report(self):
        return {"columns":self.basis.shape[0],"rows":self.matrix.shape[0],
                "rank":self.rank,"nullity":self.basis.shape[1],"rank_threshold":self.threshold,
                "normalized_constraint_basis_residual_frobenius":float(np.linalg.norm(self.matrix@self.basis)),
                "basis_orthogonality_frobenius":float(np.linalg.norm(self.basis.T@self.basis-np.eye(self.basis.shape[1])))}


def nullspace(A,n,rtol=1e-11):
    """SVD of row-normalized constraints, with explicit numerical rank gate."""
    A=np.asarray(A,float)
    if (A.ndim!=2 or A.shape[1]!=n or type(n) is not int or n<1
        or max(A.shape[0],n)*n>MAX_MATRIX_ENTRIES or not np.isfinite(A).all()
        or not 0<rtol<1e-3):
        raise ValueError("bounded finite constraint matrix required")
    scale=np.linalg.norm(A,axis=1)
    B=A[scale>0]/scale[scale>0,None]
    if len(B):
        _,s,Vh=np.linalg.svd(B,full_matrices=B.shape[0]<n)
        threshold=rtol*s[0]
        if np.any((s>=threshold/10)&(s<=10*threshold)):
            raise ValueError("ambiguous numerical constraint rank")
        rank=int(np.count_nonzero(s>threshold))
        Z=Vh[rank:].T.copy()
    else:
        s=np.empty(0);threshold=0.;rank=0;Z=np.eye(n)
    for j in range(Z.shape[1]):
        k=int(np.argmax(abs(Z[:,j])))
        if Z[k,j]<0:Z[:,j]*=-1
    if np.linalg.norm(B@Z)>max(1.,np.sqrt(n))*rtol*10:
        raise ValueError("kinematic nullspace residual exceeds rank tolerance")
    return Nullspace(B,Z,rank,s,float(threshold))


class StateChart:
    """Canonical independent *increments* on one matching joined mesh.

    Node IDs here are zero-based indices into joined reference points.
    Fluid pressure is listed separately and deliberately not perturbable.
    Velocity chart: fluid-only u, solid v, matching trace aliases.
    Geometry chart: fluid ALE d, solid history d, matching trace aliases.
    """
    def __init__(self,points,fluid_cells,solid_cells,mesh_fixed,solid_fixed,caps):
        p=_points(points);n=len(p)
        f,s=_cells(fluid_cells,n,4),_cells(solid_cells,n,4)
        F,S=set(f.ravel()),set(s.ravel());shared=F&S
        if F|S!=set(range(n)) or not shared or not F-S or not S-F:
            raise ValueError("complete matching dual-domain topology required")
        if {tuple(sorted(x)) for x in f}&{tuple(sorted(x)) for x in s}:
            raise ValueError("overlapping fluid and solid cells")
        mf,sf=_fixed(mesh_fixed,F),_fixed(solid_fixed,S)
        if any(((i,c) in mf)!=((i,c) in sf) for i in shared for c in range(3)):
            raise ValueError("incompatible shared displacement constraints")
        if not isinstance(caps,dict) or set(caps)!={1,2}:
            raise ValueError("two explicit full Cartesian caps required")
        self.cap={};face_count={}
        from itertools import combinations
        for t in f:
            for face in combinations(t.tolist(),3):
                key=tuple(sorted(face));face_count[key]=face_count.get(key,0)+1
        used=set()
        for tag,faces in sorted(caps.items()):
            faces=_cells(faces,n,3);ids=set(faces.ravel())
            if (not ids<=F or used&ids or np.ptp(p[list(ids),0])!=0.
                or any(face_count.get(tuple(sorted(x)))!=1 for x in faces)
                or any((i,0) not in mf for i in ids)):
                raise ValueError("invalid fixed-normal cap geometry or constraint")
            self.cap[tag]=faces;used|=ids
        if p[self.cap[1][0,0],0]>=p[self.cap[2][0,0],0]:
            raise ValueError("expected inlet/outlet x-plane order")
        self.points=p.copy();self.fluid=f;self.solid=s
        self.fluid_ids=F;self.solid_ids=S;self.shared=shared
        self.mesh_fixed=mf;self.solid_fixed=sf
        v=[];g=[]
        for i in range(n):
            fu=[];sv=[];md=[];sd=[]
            for c in range(3):
                solid_v=("solid_velocity",i,c) if i in S and (i,c) not in sf else None
                solid_d=("solid_displacement",i,c) if i in S and (i,c) not in sf else None
                fu.append((solid_v if i in shared else ("fluid_velocity",i,c)) if i in F else None)
                sv.append(solid_v)
                md.append((solid_d if i in shared else ("ale_displacement",i,c))
                          if i in F and (i,c) not in mf else None)
                sd.append(solid_d)
            v.append(fu+sv);g.append(md+sd)
        self.velocity_keys,vm=_make_index(v)
        self.geometry_keys,gm=_make_index(g)
        self.fu,self.sv=vm[:,:3],vm[:,3:]
        self.md,self.sd=gm[:,:3],gm[:,3:]
        self.pressure_keys=tuple(("fluid_pressure",i,3) for i in sorted(F))
        self.reference_fluid_det=tet_data(p,f)[0]
        self.reference_solid_det=tet_data(p,s)[0]

    def coordinates(self,physical,solid_d,atol=1e-12):
        """Check physical aliases/fixed values, reconstruct accepted geometry."""
        n=len(self.points);a=np.asarray(physical,float);d=_field(solid_d,n)
        if a.shape!=(n,10) or not np.isfinite(a).all() or not 0<=atol<=1e-10:
            raise ValueError("invalid complete accepted state")
        F,S=sorted(self.fluid_ids),sorted(self.solid_ids);I=sorted(self.shared)
        if (np.max(abs(a[I,:3]-a[I,7:10]))>atol or
            np.max(abs(a[I,4:7]-d[I]))>atol or
            any(abs(a[i,4+c])>atol for i,c in self.mesh_fixed) or
            any(abs(d[i,c])>atol or abs(a[i,7+c])>atol for i,c in self.solid_fixed)):
            raise ValueError("accepted matching trace or fixed component inconsistent")
        xf=self.points.copy();xs=self.points.copy()
        xf[F]+=a[F,4:7];xs[S]+=d[S]
        fd,fg=tet_data(xf,self.fluid);sd,_=tet_data(xs,self.solid)
        if np.any(fd/self.reference_fluid_det<=0) or np.any(sd/self.reference_solid_det<=0):
            raise ValueError("accepted geometry inverted")
        return xf,xs,fd,sd,fg

    def constraints(self,physical,solid_d):
        """Strict sufficient velocity tangent and first-order volume tangent.

        Enforce zero *increment* of divergence in every current fluid Tet4,
        zero normal velocity increment at every cap node, and zero first
        variation of total fluid volume for geometry. No pressure projection
        or satisfaction of native momentum equations is asserted.
        """
        xf,xs,fd,sd,grad=self.coordinates(physical,solid_d)
        nv,ng=len(self.velocity_keys),len(self.geometry_keys)
        divergence=_cell_constraint(self.fu,self.fluid,grad,nv)
        rows=[]
        for faces in self.cap.values():
            for node in np.unique(faces):
                j=self.fu[node,0]
                if j>=0:
                    row=np.zeros(nv);row[j]=1.;rows.append(row)
        cap=np.array(rows,float).reshape(-1,nv)
        volume=abs(fd)/6
        G=_cell_constraint(self.md,self.fluid,grad,ng)
        volume_gradient=volume@G
        v=nullspace(np.vstack((divergence,cap)),nv)
        g=nullspace(volume_gradient[None,:],ng)
        return {"velocity":v,"geometry":g,"cell_divergence":divergence,
                "cap_normal":cap,"volume_gradient_m2":volume_gradient,
                "fluid_volume_m3":float(volume.sum())}

    def native_rows(self,mapping,dt):
        """Independently match native trial/test slots, not the time tangent.

        mapping[(node_id,component)] = (column,test_row,trial_weight),
        with 1-based native node IDs. The trace mesh trial column aliases
        structural *velocity* with dt; the accepted trace displacement is
        instead a separate history coordinate in the geometry chart.
        """
        n=len(self.points)
        if not np.isfinite(dt) or dt<=0 or set(mapping)!={(i+1,c) for i in range(n) for c in range(10)}:
            raise ValueError("complete native map and positive dt required")
        vrows=np.full(len(self.velocity_keys),-1,int)
        grows=np.full(len(self.geometry_keys),-1,int)
        pressure={}
        rows=set()
        def bind(arr,i,col):
            if arr[i] not in (-1,col):raise ValueError("inconsistent native alias")
            arr[i]=col
        for i in range(n):
            for c in range(10):
                col,test,w=mapping[i+1,c]
                if c<3:
                    j=self.fu[i,c];arr=vrows;trace=False
                elif c==3:
                    j=0 if i in self.fluid_ids else -1;arr=None;trace=False
                elif c<7:
                    trace=i in self.shared
                    j=self.sv[i,c-4] if trace else self.md[i,c-4]
                    arr=vrows if trace else grows
                else:
                    j=self.sv[i,c-7];arr=vrows;trace=False
                if j<0:
                    if (col,test,w)!=(-1,-1,0.):raise ValueError("native inactive/fixed slot mismatch")
                    continue
                if col<0 or test!=(-1 if trace else col) or w!=(dt if trace else 1.):
                    raise ValueError("native trial/test slot mismatch")
                rows.add(col)
                if arr is not None:bind(arr,j,col)
                else:pressure[i]=col
        if np.any(vrows<0):raise ValueError("missing native velocity row")
        # Only independent interior fluid mesh coordinates have a Newton row.
        for j,key in enumerate(self.geometry_keys):
            if (grows[j]>=0)!=(key[0]=="ale_displacement"):
                raise ValueError("solid history incorrectly identified as Newton row")
        independent=list(vrows)+[x for x in grows if x>=0]+list(pressure.values())
        if len(set(independent))!=len(independent) or set(independent)!=rows or rows!=set(range(len(rows))):
            raise ValueError("native rows not in one-to-one independent correspondence")
        return {"velocity_rows":vrows,"geometry_newton_rows":grows,
                "pressure_rows":np.array([pressure[i] for _,i,_ in self.pressure_keys],int),
                "native_rows":len(rows)}

    def geometry_probe(self,physical,solid_d,direction,epsilon):
        """Finite geometry check only: does not publish a restart or alter q."""
        if not np.isfinite(epsilon) or epsilon<=0:
            raise ValueError("positive geometry amplitude required")
        xf,xs,fd,sd,grad=self.coordinates(physical,solid_d)
        z=_vector(direction,len(self.geometry_keys))
        dm=expand(self.md,z);ds=expand(self.sd,z)
        D=_cell_constraint(self.md,self.fluid,grad,len(z))
        vol=abs(fd)/6
        linear=float(vol@(D@z))
        out={}
        for sign,name in ((1.,"plus"),(-1.,"minus")):
            new_f,_=tet_data(xf+sign*epsilon*dm,self.fluid)
            new_s,_=tet_data(xs+sign*epsilon*ds,self.solid)
            jf=new_f/self.reference_fluid_det;js=new_s/self.reference_solid_det
            if min(jf.min(),js.min())<=0:raise ValueError("perturbation inverts a cell")
            out[name]={"volume_change_m3":float((abs(new_f)/6-vol).sum()),
                       "linear_volume_change_m3":sign*epsilon*linear,
                       "minimum_fluid_j":float(jf.min()),"minimum_solid_j":float(js.min())}
        return {"epsilon_m":epsilon,"first_volume_variation_m2":linear,
                "paired":out,"scope":"kinematic geometry only; finite volume closure and equilibrium not certified"}
