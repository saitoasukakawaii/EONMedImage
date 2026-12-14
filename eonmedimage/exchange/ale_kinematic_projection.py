"""Reference Laplace ALE extension and finite-volume kinematic projection.

This deliberately matches the *reference Laplace* mesh law, not the
optional updated-geometry elasticity law. No native restart mutation.
The velocity repair preserves the accepted cellwise divergence and
cap-normal velocities; it is not a momentum/pressure DAE solve.
"""
import math
from dataclasses import dataclass

import numpy as np

from .state_chart import StateChart, expand, gather_aliases, tet_data

LIMIT=8_000_000


def _finite(x,shape,name):
    a=np.asarray(x,float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError("invalid "+name)
    return a


def _norm(x):
    return float(np.linalg.norm(x))


def _positive(x,name):
    if isinstance(x,(bool,np.bool_)) or not math.isfinite(x) or x<=0:
        raise ValueError("invalid "+name)
    return float(x)


def assemble_laplace(chart):
    """Assemble reference scalar Laplace blocks in the geometry chart."""
    n=len(chart.geometry_keys)
    if n*n>LIMIT:raise ValueError("ALE dense reference budget exceeded")
    det,grad=tet_data(chart.points,chart.fluid)
    K=np.zeros((n,n))
    for ids,g,V in zip(chart.fluid,grad,abs(det)/6):
        k=V*(g@g.T)
        for c in range(3):
            rows=chart.md[ids,c];active=rows>=0
            ii=rows[active]
            K[np.ix_(ii,ii)]+=k[np.ix_(active,active)]
    return K


@dataclass(frozen=True)
class Extension:
    K: np.ndarray
    E: np.ndarray
    interior: np.ndarray
    wall: np.ndarray

    def extend(self,z):
        return self.E@_finite(z,(len(self.wall),),"solid history increment")

    def free_residual(self,g):
        return (self.K@_finite(g,(len(self.K),),"geometry history"))[self.interior]


def laplace_extension(chart):
    K=assemble_laplace(chart)
    interior=np.array([i for i,k in enumerate(chart.geometry_keys) if k[0]=="ale_displacement"],int)
    wall=np.array([i for i,k in enumerate(chart.geometry_keys) if k[0]=="solid_displacement"],int)
    if not len(wall) or len(interior)+len(wall)!=len(K):
        raise ValueError("unsupported independent geometry chart")
    E=np.zeros((len(K),len(wall)));E[wall]=np.eye(len(wall))
    if len(interior):
        A=K[np.ix_(interior,interior)]
        B=K[np.ix_(interior,wall)]
        try:
            L=np.linalg.cholesky(A)
        except np.linalg.LinAlgError as e:
            raise ValueError("unanchored or indefinite ALE interior system") from e
        E[interior]=-np.linalg.solve(L.T,np.linalg.solve(L,B))
        if _norm(A@E[interior]+B)>1e-10*max(_norm(B),np.finfo(float).tiny):
            raise ValueError("reference ALE extension residual too large")
    return Extension(K,E,interior,wall)


def accepted_coordinates(chart,physical,solid_d):
    a=np.asarray(physical,float);d=np.asarray(solid_d,float)
    chart.coordinates(a,d)
    n=len(chart.points);F=sorted(chart.fluid_ids);S=sorted(chart.solid_ids)
    uf=np.zeros((n,3));vs=np.zeros_like(uf);dm=np.zeros_like(uf);ds=np.zeros_like(uf)
    uf[F]=a[F,:3];vs[S]=a[S,7:10];dm[F]=a[F,4:7];ds[S]=d[S]
    v=gather_aliases(len(chart.velocity_keys),((chart.fu,uf),(chart.sv,vs)))
    g=gather_aliases(len(chart.geometry_keys),((chart.md,dm),(chart.sd,ds)))
    return v,g


def with_geometry(chart,physical,solid_d,increment):
    """Return detached physical/history arrays; no reduced Newton update."""
    a=np.array(physical,float,copy=True);d=np.array(solid_d,float,copy=True)
    q=_finite(increment,(len(chart.geometry_keys),),"geometry increment")
    F=sorted(chart.fluid_ids);S=sorted(chart.solid_ids)
    a[F,4:7]+=expand(chart.md,q)[F];d[S]+=expand(chart.sd,q)[S]
    chart.coordinates(a,d)
    return a,d


def volume_data(chart,physical,solid_d):
    xf,xs,fd,sd,grad=chart.coordinates(physical,solid_d)
    volumes=abs(fd)/6
    g=np.zeros(len(chart.geometry_keys))
    for ids,gr,V in zip(chart.fluid,grad,volumes):
        row=chart.md[ids].ravel();val=V*gr.ravel();mask=row>=0
        np.add.at(g,row[mask],val[mask])
    return {"volume_m3":math.fsum(volumes.tolist()),"gradient":g,
            "min_fluid_j":float(min(fd/chart.reference_fluid_det)),
            "min_solid_j":float(min(sd/chart.reference_solid_det))}


def finite_volume_pair(chart,physical,solid_d,ext,direction,amplitude,*,
                       relative_tolerance=5e-13,max_correction_fraction=.25,max_iterations=12):
    """Project solid history direction to the tangent and correct both signs.

    Every iterate uses a fresh harmonic ALE extension. The scalar
    correction direction is the nonzero volume gradient in the
    *solid-history* coordinates. Changing only interior ALE nodes
    cannot correct the enclosed volume with a fixed boundary.
    """
    eps=_positive(amplitude,"geometry amplitude")
    rtol=_positive(relative_tolerance,"relative volume tolerance")
    fraction=_positive(max_correction_fraction,"correction budget")
    if not 64*np.finfo(float).eps<=rtol<=1e-9 or not 0<fraction<=1 or type(max_iterations) is not int or not 1<=max_iterations<=32:
        raise ValueError("unreviewed finite-volume correction controls")
    base=volume_data(chart,physical,solid_d);V0=base["volume_m3"]
    tol=rtol*V0
    grad=ext.E.T@base["gradient"];gn=_norm(grad)
    if not math.isfinite(gn) or gn<=np.finfo(float).tiny:
        raise ValueError("no controllable volume direction")
    normal=grad/gn
    z=_finite(direction,(len(ext.wall),),"wall probe direction")
    zn=_norm(z)
    tangent=z-normal*float(normal@z)
    tn=_norm(tangent)
    if zn==0 or tn<=1e-12*zn:
        raise ValueError("empty independent volume-tangent probe")
    tangent/=tn
    dtan=ext.extend(tangent);dnormal=ext.extend(normal)
    _,g0=accepted_coordinates(chart,physical,solid_d)
    base_res=ext.free_residual(g0)
    arrays={};out={}
    for sign,label in ((1.,"plus"),(-1.,"minus")):
        q0=sign*eps*dtan
        def evaluate(alpha):
            q=q0+alpha*dnormal
            a,d=with_geometry(chart,physical,solid_d,q)
            m=volume_data(chart,a,d)
            return q,a,d,m,m["volume_m3"]-V0
        alpha=0.;q,a,d,m,f=evaluate(alpha)
        before=f
        history=[{"iteration":0,"correction_m":0.,"volume_error_m3":f}]
        for k in range(max_iterations):
            if abs(f)<=tol:break
            derivative=float(m["gradient"]@dnormal)
            if not math.isfinite(derivative) or abs(derivative)<=1e-12*gn:
                raise ValueError("finite-volume correction derivative degenerate")
            step=-f/derivative
            accepted=False
            for j in range(20):
                trial=alpha+step*(.5**j)
                if abs(trial)>fraction*eps:continue
                try:
                    nq,na,nd,nm,nf=evaluate(trial)
                except ValueError:
                    continue
                if abs(nf)<abs(f):
                    alpha=trial;q,a,d,m,f=nq,na,nd,nm,nf
                    history.append({"iteration":k+1,"correction_m":alpha,"volume_error_m3":f})
                    accepted=True;break
            if not accepted:raise ValueError("finite-volume correction failed within budget")
        if abs(f)>tol:raise ValueError("finite-volume correction did not converge")
        # Residual of the *increment* and difference of absolute free
        # residuals. Do not claim that the accepted state was exact.
        res=ext.free_residual(q)
        scale=max(_norm(ext.K@q),np.finfo(float).tiny)
        if _norm(res)>1e-10*scale:raise ValueError("corrected increment lost harmonic extension")
        arrays[label]=(a,d,q)
        out[label]={"uncorrected_volume_error_m3":before,"corrected_volume_error_m3":f,
                    "corrected_volume_m3":m["volume_m3"],"correction_m":alpha,
                    "correction_fraction":abs(alpha)/eps,"min_fluid_j":m["min_fluid_j"],
                    "min_solid_j":m["min_solid_j"],"iterations":history,
                    "relative_ale_increment_residual":_norm(res)/scale,
                    "ale_absolute_free_residual_change":_norm(ext.free_residual(g0+q)-base_res)}
    return {"reference_volume_m3":V0,"volume_tolerance_m3":tol,
            "amplitude_m":eps,"solid_history_dimension":len(ext.wall),
            "interior_ale_dimension":len(ext.interior),
            "first_volume_variation_m2":float(grad@tangent),
            "accepted_absolute_ale_free_residual_l2":_norm(base_res),
            "pairs":out,"scope":"reference Laplace extension and finite volume correction within explicit tolerance"},arrays


def velocity_mass(chart,physical,solid_d,fluid_density,solid_density):
    """Consistent P1 kinetic metric: current fluid / reference solid mass."""
    rho_f=_positive(fluid_density,"fluid density");rho_s=_positive(solid_density,"solid density")
    xf,xs,fd,sd,grad=chart.coordinates(physical,solid_d)
    n=len(chart.velocity_keys)
    if n*n>LIMIT:raise ValueError("velocity mass budget exceeded")
    M=np.zeros((n,n));factor=(np.ones((4,4))+np.eye(4))/20
    for cells,vol,rho,index in ((chart.fluid,abs(fd)/6,rho_f,chart.fu),
                                (chart.solid,abs(chart.reference_solid_det)/6,rho_s,chart.sv)):
        for ids,V in zip(cells,vol):
            k=rho*V*factor
            for c in range(3):
                row=index[ids,c];mask=row>=0;ii=row[mask]
                M[np.ix_(ii,ii)]+=k[np.ix_(mask,mask)]
    return M


def velocity_constraints(chart,physical,solid_d):
    xf,xs,fd,sd,grad=chart.coordinates(physical,solid_d)
    n=len(chart.velocity_keys)
    if len(chart.fluid)*n>LIMIT:raise ValueError("velocity constraint budget exceeded")
    A=np.zeros((len(chart.fluid),n));cap=[]
    for i,(ids,g) in enumerate(zip(chart.fluid,grad)):
        row=chart.fu[ids].ravel();mask=row>=0
        np.add.at(A[i],row[mask],g.ravel()[mask])
    for faces in chart.cap.values():
        for i in np.unique(faces):
            j=chart.fu[i,0]
            if j>=0:
                row=np.zeros(n);row[j]=1.;cap.append(row)
    return A,np.asarray(cap,float).reshape(-1,n)


def cap_flux_audit(chart,old_physical,old_solid,new_physical,new_solid):
    """Exact P1 cap quadrature on each configuration, outward-positive SI flux.

    The state chart is restricted to two fixed-normal Cartesian x caps.
    Check the sign against the adjacent fluid cell rather than trusting
    triangle winding. This reports a defect; it does not impose flux
    preservation or certify native DAE equilibrium.
    """
    from itertools import combinations

    accepted_coordinates(chart,old_physical,old_solid)
    accepted_coordinates(chart,new_physical,new_solid)
    x0=chart.coordinates(old_physical,old_solid)[0]
    x1=chart.coordinates(new_physical,new_solid)[0]
    u0=np.asarray(old_physical,float)[:,:3]
    u1=np.asarray(new_physical,float)[:,:3]
    cap_keys={tuple(sorted(face)) for faces in chart.cap.values() for face in faces}
    owners={}
    for tet in chart.fluid:
        for face in combinations(tet.tolist(),3):
            key=tuple(sorted(face))
            if key in cap_keys:
                if key in owners:
                    raise ValueError("cap face must have one fluid owner")
                owners[key]=next(i for i in tet if i not in face)
    if set(owners)!=cap_keys:
        raise ValueError("cap face lacks fluid owner")

    def integrate(x,faces,sign,u):
        plane=x[np.unique(faces),0]
        if np.ptp(plane)!=0:
            raise ValueError("cap flux audit requires fixed Cartesian plane")
        areas=[];flux=[]
        for face in faces:
            a,b,c=x[face]
            opposite=owners[tuple(sorted(face))]
            if sign*(x[opposite,0]-a[0])>=0:
                raise ValueError("cap outward normal inconsistent with fluid owner")
            area=abs((b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]))/2
            if not math.isfinite(area) or area<=0:
                raise ValueError("invalid current cap triangle area")
            areas.append(float(area))
            flux.append(sign*float(area)*math.fsum(u[face,0].tolist())/3)
        A,Q=math.fsum(areas),math.fsum(flux)
        if not math.isfinite(A) or not math.isfinite(Q):
            raise ValueError("nonfinite cap quadrature")
        return A,Q

    ports={}
    for tag,faces in sorted(chart.cap.items()):
        sign=-1 if tag==1 else 1
        A0,Q0=integrate(x0,faces,sign,u0)
        A1,Qgeometry=integrate(x1,faces,sign,u0)
        _,Q1=integrate(x1,faces,sign,u1)
        ports[str(tag)]={"outward_normal_x":sign,"reference_area_m2":A0,
            "current_area_m2":A1,"area_change_m2":A1-A0,
            "accepted_outward_flux_m3_s":Q0,
            "geometry_only_outward_flux_m3_s":Qgeometry,
            "repaired_outward_flux_m3_s":Q1,
            "geometry_flux_change_m3_s":Qgeometry-Q0,
            "velocity_flux_change_m3_s":Q1-Qgeometry,
            "total_flux_change_m3_s":Q1-Q0}
    return {"ports":ports,
            "net_outward_flux_change_m3_s":math.fsum(
                p["total_flux_change_m3_s"] for p in ports.values()),
            "scope":"instantaneous physical cap flux audit, not a time-window inventory or DAE conservation gate"}


def minimum_metric_correction(A,b,M,*,rank_rtol=1e-11,residual_rtol=1e-9):
    """Minimum x^T M x subject to A x=b; reject incompatible constraints."""
    A=np.asarray(A,float)
    if A.ndim!=2 or not np.isfinite(A).all() or A.size>LIMIT:
        raise ValueError("invalid constraint matrix")
    m,n=A.shape;b=_finite(b,(m,),"constraint target");M=_finite(M,(n,n),"velocity metric")
    if not 0<rank_rtol<1e-3 or not 0<residual_rtol<1e-3 or not np.allclose(M,M.T,rtol=1e-13,atol=0):
        raise ValueError("invalid projection tolerances or nonsymmetric metric")
    try:L=np.linalg.cholesky(M)
    except np.linalg.LinAlgError as e:raise ValueError("nonpositive kinetic metric") from e
    C=np.linalg.solve(L,A.T).T
    scale=np.linalg.norm(C,axis=1);mask=scale>0
    if np.any(b[~mask]!=0):raise ValueError("incompatible zero constraint row")
    if not mask.any():
        return np.zeros(n),{"rank":0,"scaled_residual_l2":0.,"kinetic_correction_j":0.}
    C=C[mask]/scale[mask,None];rhs=b[mask]/scale[mask]
    U,s,Vh=np.linalg.svd(C,full_matrices=False)
    cutoff=rank_rtol*s[0]
    if np.any((s>=cutoff/10)&(s<=10*cutoff)):
        raise ValueError("ambiguous constraint rank")
    rank=int(np.count_nonzero(s>cutoff))
    z=Vh[:rank].T@((U[:,:rank].T@rhs)/s[:rank])
    error=_norm(C@z-rhs)
    limit=residual_rtol*max(_norm(rhs),np.finfo(float).tiny)
    if error>limit:raise ValueError("incompatible velocity constraints")
    x=np.linalg.solve(L.T,z)
    return x,{"rank":rank,"scaled_residual_l2":error,
              "scaled_residual_limit":limit,"kinetic_correction_j":.5*float(z@z)}


def recover_velocity(chart,old_physical,old_solid,new_physical,new_solid,
                     fluid_density,solid_density):
    """Preserve old weak-state observables via strict kinematic constraints.

    Preserve *each accepted cell's divergence*, not replace it with zero
    (the stabilized native solution need not be pointwise solenoidal).
    Preserve each cap normal velocity; cap area can change, so integrated
    port flux is not claimed unchanged. Pressure remains frozen.
    """
    v,_=accepted_coordinates(chart,old_physical,old_solid)
    new_v,_=accepted_coordinates(chart,new_physical,new_solid)
    if not np.array_equal(v,new_v):
        raise ValueError("geometry stage already changed velocity")
    A0,C0=velocity_constraints(chart,old_physical,old_solid)
    A1,C1=velocity_constraints(chart,new_physical,new_solid)
    if not np.array_equal(C0,C1):raise ValueError("cap topology changed")
    rhs=(A0-A1)@v
    M=velocity_mass(chart,new_physical,new_solid,fluid_density,solid_density)
    delta,report=minimum_metric_correction(np.vstack((A1,C1)),
        np.concatenate((rhs,np.zeros(len(C1)))),M)
    w=v+delta
    a=np.array(new_physical,copy=True);F=sorted(chart.fluid_ids);S=sorted(chart.solid_ids)
    a[F,:3]=expand(chart.fu,w)[F];a[S,7:10]=expand(chart.sv,w)[S]
    # Recheck independently on the actual detached fields.
    got,_=accepted_coordinates(chart,a,new_solid)
    if not np.array_equal(w,got) or not np.array_equal(a[:,3:7],np.asarray(new_physical)[:,3:7]):
        raise ValueError("velocity repair changed nonvelocity fields")
    return a,{**report,"velocity_correction_l2_m_s":_norm(delta),
              "cell_divergence_defect_before_s_inv":_norm(A1@v-A0@v),
              "cell_divergence_defect_after_s_inv":_norm(A1@got-A0@v),
              "normal_cap_velocity_defect_m_s":_norm(C1@(got-v)),
              "pressure_unchanged":True,
              "cap_flux_audit":cap_flux_audit(chart,old_physical,old_solid,a,new_solid),
              "scope":"mass-metric kinematic correction, not pressure or momentum equilibrium"}
