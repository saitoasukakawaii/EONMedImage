"""Explicit velocity calibration and physical plane quadrature; no guessed VENC or signs."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates
from ..core.image import Spatial


def phase_to_velocity(phase_rad,venc_m_s,*,background_rad=0,wrap_cycles=None):
    p=np.asarray(phase_rad,float); bg=np.asarray(background_rad,float)
    if not np.isfinite(p).all() or not np.isfinite(bg).all() or not np.isfinite(venc_m_s) or venc_m_s<=0 or (np.abs(p)>np.pi+1e-7).any(): raise ValueError('wrapped radians in [-pi,pi] and positive VENC required')
    if wrap_cycles is None: k=0
    else:
        k=np.asarray(wrap_cycles)
        if k.dtype.kind not in 'iu' or k.shape!=p.shape: raise ValueError('explicit integer alias corrections on the phase grid required')
    return (p+2*np.pi*k-bg)*venc_m_s/np.pi


def background_phase(phase_rad,stationary):
    p=np.asarray(phase_rad,float); m=np.asarray(stationary)
    if p.shape!=m.shape or m.dtype.kind!='b' or not m.any() or not np.isfinite(p).all(): raise ValueError('aligned stationary tissue mask required')
    z=np.mean(np.exp(1j*p[m]))
    if abs(z)<.1: raise ValueError('incoherent stationary phase')
    return float(np.angle(z))


def integrate_pcmri(normal_velocity_m_s,mask,pixel_spacing_mm):
    """Per-frame Q, in m³/s. Data shape (t,u,v); static or phase-specific mask."""
    u=np.asarray(normal_velocity_m_s,float); m=np.asarray(mask); sp=np.asarray(pixel_spacing_mm,float)
    if u.ndim!=3 or not np.isfinite(u).all() or m.dtype.kind!='b' or m.shape not in (u.shape,u.shape[1:]) or sp.shape!=(2,) or not np.isfinite(sp).all() or (sp<=0).any(): raise ValueError('finite through-plane frames, aligned binary mask and positive spacing required')
    m=np.broadcast_to(m,u.shape)
    if not m.any(axis=(1,2)).all(): raise ValueError('empty section')
    return np.sum(np.where(m,u,0),axis=(1,2))*np.prod(sp)*1e-6


@dataclass(frozen=True)
class FlowSeries:
    velocity: np.ndarray  # (time,x,y,z,3), LPS components m/s
    times_s: np.ndarray
    spatial: Spatial

    def __post_init__(self):
        v=np.array(self.velocity,float,copy=True); t=np.array(self.times_s,float,copy=True)
        if v.ndim!=5 or v.shape[-1]!=3 or min(v.shape)<1 or t.shape!=(v.shape[0],) or len(t)<2 or not np.isfinite(v).all() or not np.isfinite(t).all() or (np.diff(t)<=0).any() or not isinstance(self.spatial,Spatial): raise ValueError('finite LPS flow series with increasing times required')
        for name,a in [('velocity',v),('times_s',t)]: a.setflags(write=False); object.__setattr__(self,name,a)

    def sample_plane(self,frame,u_mm,v_mm,mask):
        u,v=np.asarray(u_mm,float),np.asarray(v_mm,float); m=np.asarray(mask)
        if any(a.ndim!=1 or len(a)<2 or not np.isfinite(a).all() or (np.diff(a)<=0).any() or not np.allclose(np.diff(a),np.diff(a)[0]) for a in (u,v)) or m.shape!=(len(u),len(v)) or m.dtype.kind!='b' or not m.any(): raise ValueError('regular plane sample grid and nonempty mask required')
        uv=np.stack(np.meshgrid(u,v,indexing='ij'),axis=-1); xyz=frame.world(uv); idx=self.spatial.index(xyz)
        if (idx[m]<-1e-8).any() or (idx[m]>np.asarray(self.velocity.shape[1:4])-1+1e-8).any(): raise ValueError('section outside measured field')
        coords=np.moveaxis(np.clip(idx,0,np.asarray(self.velocity.shape[1:4])-1),-1,0)
        profile=np.stack([np.stack([map_coordinates(a[...,j],coords,order=1,mode='nearest') for j in range(3)],axis=-1) for a in self.velocity])
        profile[:,~m]=0
        return profile,integrate_pcmri(profile@frame.tangent,m,[u[1]-u[0],v[1]-v[0]])


def cycle_volume(times_s,flow_m3_s,period_s):
    t,q=np.asarray(times_s,float),np.asarray(flow_m3_s,float)
    if t.ndim!=1 or len(t)<2 or q.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(q).all() or not np.isfinite(period_s) or period_s<=0 or t[0]!=0 or t[-1]>=period_s or (np.diff(t)<=0).any(): raise ValueError('unique phases start at 0 and exclude period endpoint')
    tt=np.r_[t,period_s]; qq=np.r_[q,q[0]]
    return float(np.sum(np.diff(tt)*(qq[:-1]+qq[1:])*.5))


def read_flow(path):
    """Explicit portable calibrated NPZ; vendor-specific DICOM phase decoding is not implied."""
    import json
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(f['metadata'].item())
        if meta.get('velocity_units')!='m/s' or meta.get('vector_basis')!='LPS' or meta.get('time_units')!='s' or meta.get('axis_order')!='txyzv': raise ValueError('explicit calibrated flow units and basis required')
        return FlowSeries(f['velocity'],f['times_s'],Spatial.from_dict(meta['spatial']))


def write_flow(series,path):
    import json
    from pathlib import Path
    if Path(path).suffix!='.npz': raise ValueError('NPZ required')
    meta={'velocity_units':'m/s','vector_basis':'LPS','time_units':'s','axis_order':'txyzv','spatial':series.spatial.to_dict()}
    with open(path,'xb') as f: np.savez_compressed(f,velocity=series.velocity,times_s=series.times_s,metadata=json.dumps(meta))


def write_waveform(times_s,flow_m3_s,path):
    import csv
    t,q=np.asarray(times_s,float),np.asarray(flow_m3_s,float)
    if t.ndim!=1 or len(t)<2 or q.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(q).all() or (np.diff(t)<=0).any(): raise ValueError('finite monotonic flow waveform required')
    with open(path,'x',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['time_s','flow_m3_s']); w.writerows(zip(t,q))


def flow_from_components(frames,times_s,*,basis,velocity_units):
    """Import calibrated scalar component volumes, three per frame, on one physical grid.
    basis is LPS, RAS, or image_axes; image axes are the spatial direction columns.
    No vendor phase encoding or motion correction is inferred.
    """
    from ..io.volume import read_volume
    scales={'m/s':1.,'cm/s':.01,'mm/s':.001}
    if basis not in ('LPS','RAS','image_axes') or velocity_units not in scales: raise ValueError('explicit supported basis and velocity units required')
    ref=None; values=[]
    for frame in frames:
        if len(frame)!=3: raise ValueError('three velocity component volumes per phase required')
        fields=[read_volume(p) for p in frame]
        if ref is None: ref=fields[0]
        if any(f.shape!=ref.shape or not f.spatial.same(ref.spatial) for f in fields): raise ValueError('flow component grids differ; explicitly register first')
        values.append(np.stack([f.data for f in fields],axis=-1))
    if ref is None: raise ValueError('empty flow frame list')
    v=np.asarray(values,float)*scales[velocity_units]
    if basis=='RAS': v*=np.array([-1,-1,1])
    elif basis=='image_axes': v=v@ref.spatial.direction.T
    return FlowSeries(v,times_s,ref.spatial)
