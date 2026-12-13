"""Explicit labelled dissection anatomy. Communication is measured, not inferred from intensity."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from ..core.image import ImageVolume
from ..reconstruction import mask_to_surface


@dataclass(frozen=True)
class Tear:
    name: str
    mask: ImageVolume


@dataclass(frozen=True)
class Dissection:
    true_lumen: ImageVolume
    false_lumen: ImageVolume
    flap: ImageVolume
    tears: tuple = ()
    wall: ImageVolume | None = None
    thrombus: ImageVolume | None = None
    allow_disconnected_false_lumen: bool = False

    def __post_init__(self):
        if type(self.allow_disconnected_false_lumen)!=bool: raise ValueError('explicit boolean false lumen policy required')
        ref = self.true_lumen
        fields = [ref, self.false_lumen, self.flap]
        fields += [v for v in (self.wall, self.thrombus) if v is not None]
        fields += [t.mask for t in self.tears]
        if any(v.kind != 'mask' or v.shape != ref.shape or not v.spatial.same(ref.spatial) or not v.data.any() for v in fields):
            raise ValueError('nonempty aligned binary anatomical masks required')
        total = np.zeros(ref.shape, np.uint16)
        for v in fields:
            total += v.data.astype(np.uint16)
        if (total > 1).any():
            raise ValueError('anatomical masks must be mutually exclusive')
        names = [t.name for t in self.tears]
        if any(not isinstance(n,str) or not n for n in names) or len(set(names)) != len(names):
            raise ValueError('unique explicit tear names required')
        self.report()  # fail on unsupported or unannotated communication

    def report(self):
        s = ndi.generate_binary_structure(3, 1)
        tl, fl, flap = (v.data.astype(bool) for v in (self.true_lumen,self.false_lumen,self.flap))
        fl_ids,nfl=ndi.label(fl,s)
        if ndi.label(tl,s)[1]!=1 or (nfl!=1 and not self.allow_disconnected_false_lumen):
            raise ValueError('each lumen must be face-connected unless explicit multi-FL policy')
        if self.allow_disconnected_false_lumen and not all(np.any(ndi.binary_dilation(fl_ids==i,s)&flap) for i in range(1,nfl+1)):
            raise ValueError('each false lumen component must border the reviewed flap')
        dt, df = ndi.binary_dilation(tl,s), ndi.binary_dilation(fl,s)
        if np.any(dt & fl):
            raise ValueError('unlabelled true/false communication; annotate the tear volume')
        if not np.any(dt & flap) or not np.any(df & flap):
            raise ValueError('flap must border both lumina')
        fluid = tl | fl
        tears=[]
        for t in self.tears:
            m=t.mask.data.astype(bool)
            if ndi.label(m,s)[1]!=1 or not np.any(m&dt) or not np.any(m&df):
                raise ValueError('each tear must be connected and touch both lumina')
            if np.any(ndi.binary_dilation(m,s) & (fluid & ~(tl|fl))):
                raise ValueError('separate tears must not touch')
            fluid |= m
            # Sum exposed voxel-face areas at each tear/lumen interface; not a smooth orifice area.
            def contact(a,b):
                area=0.
                for axis in range(3):
                    lo=[slice(None)]*3; hi=lo.copy(); lo[axis]=slice(None,-1); hi[axis]=slice(1,None)
                    lo,hi=tuple(lo),tuple(hi)
                    area += float(((a[lo]&b[hi])|(b[lo]&a[hi])).sum())*np.prod(np.delete(self.true_lumen.spatial.spacing,axis))
                return float(area)
            tears.append({'name':t.name,'tl_contact_mm2':contact(m,tl),'fl_contact_mm2':contact(m,fl)})
        voxel=float(np.prod(self.true_lumen.spatial.spacing))
        volumes={'true_lumen':float(tl.sum()*voxel),'false_lumen':float(fl.sum()*voxel),'flap':float(flap.sum()*voxel)}
        for name in ('wall','thrombus'):
            v=getattr(self,name)
            if v is not None: volumes[name]=float(v.data.sum()*voxel)
        report={'volumes_mm3':volumes,'tears':tears,'fluid_components':int(ndi.label(fluid,s)[1]),'contact_area_method':'voxel_faces_not_smooth_orifice'}
        if self.allow_disconnected_false_lumen:
            fluid_ids,_=ndi.label(fluid,s); connected_id=int(fluid_ids[tl][0])
            report['false_lumen_components']=[{'id':i,'volume_mm3':float((fl_ids==i).sum()*voxel),
                'connected_to_true_lumen':bool(np.any((fl_ids==i)&(fluid_ids==connected_id))),
                'contacting_tears':[t.name for t in self.tears if np.any(ndi.binary_dilation(t.mask.data.astype(bool),s)&(fl_ids==i))]}
                for i in range(1,nfl+1)]
        return report

    def fluid_mask(self):
        m=self.true_lumen.data.astype(bool)|self.false_lumen.data.astype(bool)
        for t in self.tears: m |= t.mask.data.astype(bool)
        return self.true_lumen.with_data(m,'mask')

    def surfaces(self):
        """Independent visualization surfaces, not conforming FSI interface meshes."""
        out={'fluid':mask_to_surface(self.fluid_mask()),'flap':mask_to_surface(self.flap)}
        for name in ('wall','thrombus'):
            v=getattr(self,name)
            if v is not None: out[name]=mask_to_surface(v)
        return out


def phantom():
    """An explicit two-tear labelled straight cylindrical digital phantom."""
    from ..core.image import Spatial
    shape=(41,41,61); sp=Spatial([-10,-10,-15],[.5,.5,.5])
    x,y,z=np.meshgrid(*[np.arange(n)*s+o for n,s,o in zip(shape,sp.spacing,sp.origin)],indexing='ij')
    lumen=x*x+y*y<=25; wall=(x*x+y*y<=36)&~lumen
    central=lumen&(np.abs(x)<=.25)
    a=central&(np.abs(y)<=1.5)&(np.abs(z+8)<=1)
    b=central&(np.abs(y)<=1)&(np.abs(z-8)<=1)
    def v(m): return ImageVolume(m,sp,'mask')
    return Dissection(v(lumen&(x<-.25)),v(lumen&(x>.25)),v(central&~a&~b),(Tear('proximal',v(a)),Tear('distal',v(b))),v(wall))


def from_combined_lumen(true_lumen,false_lumen,flap,combined_lumen,*,wall=None,thrombus=None,allow_disconnected_false_lumen=False):
    """Find candidate tears only in the residual of reviewed segmentation masks.

    Every residual connected component must bridge both lumina. This is not
    tear detection from raw CTA; no candidate is selected or discarded silently.
    """
    ref=true_lumen
    for v in (ref,false_lumen,flap,combined_lumen):
        if v.kind!='mask' or v.shape!=ref.shape or not v.spatial.same(ref.spatial):
            raise ValueError('aligned binary lumen masks required')
    tl,fl,full=(v.data.astype(bool) for v in (ref,false_lumen,combined_lumen))
    if np.any(tl&fl) or np.any((tl|fl)&~full):
        raise ValueError('disjoint lumina must be subsets of combined lumen')
    residual=full&~(tl|fl)
    if np.any(residual&flap.data.astype(bool)):
        raise ValueError('candidate tear overlaps flap')
    regions,n=ndi.label(residual,ndi.generate_binary_structure(3,1))
    tears=tuple(Tear(f'candidate_{i:03d}',ref.with_data(regions==i,'mask')) for i in range(1,n+1))
    result=Dissection(ref,false_lumen,flap,tears,wall,thrombus,allow_disconnected_false_lumen)
    if not np.array_equal(result.fluid_mask().data,full):
        raise ValueError('candidate tear reconstruction changed combined lumen')
    return result
