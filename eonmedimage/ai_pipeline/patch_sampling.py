"""Bounded foreground rank indexing for decoded arrays and read-only mmap.

Each block is scanned once to count labels, and subsequently only the
selected block is searched per foreground draw. Class mode draws classes
uniformly, then voxels uniformly within that class. This does not balance
voxel counts in complete patches or infer an optimal sampling policy.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ForegroundIndex:
    shape:tuple
    block:int
    ids:tuple
    foreground:np.ndarray
    classes:dict

    @classmethod
    def build(cls,labels,*,block=1_000_000,by_class=False,max_index_bytes=64_000_000):
        a=np.asarray(labels)
        if a.ndim!=3 or min(a.shape)<1 or a.dtype.kind not in "bui" or not a.flags.c_contiguous:
            raise ValueError("contiguous nonnegative integer label grid required")
        if type(block)is not int or block<1 or block>4_000_000 or type(max_index_bytes)is not int or max_index_bytes<8:
            raise ValueError("positive bounded index budget required")
        if type(by_class)is not bool: raise ValueError("explicit index mode required")
        flat=a.reshape(-1); n=(flat.size+block-1)//block
        if n*8>max_index_bytes: raise ValueError("foreground index exceeds memory budget")
        ids=set(); fg=np.zeros(n,np.int64); counts={}
        for i,start in enumerate(range(0,flat.size,block)):
            chunk=flat[start:start+block]
            values,sizes=np.unique(chunk,return_counts=True)
            if int(values[0])<0: raise ValueError("negative cached label")
            ids.update(map(int,values))
            if len(ids)>4096: raise ValueError("label vocabulary exceeds index budget")
            fg[i]=int(chunk.size-(sizes[0] if values[0]==0 else 0))
            if by_class:
                for k,count in zip(values,sizes):
                    k=int(k)
                    if not k: continue
                    if k not in counts:
                        if (len(counts)+2)*n*8>max_index_bytes:
                            raise ValueError("class index exceeds memory budget")
                        counts[k]=np.zeros(n,np.int64)
                    counts[k][i]=int(count)
        if not fg.any(): raise ValueError("empty foreground label grid")
        np.cumsum(fg,out=fg); fg.setflags(write=False)
        for v in counts.values(): np.cumsum(v,out=v); v.setflags(write=False)
        return cls(tuple(a.shape),block,tuple(sorted(ids)),fg,counts)

    def draw(self,labels,rng,*,mode):
        a=np.asarray(labels)
        if tuple(a.shape)!=self.shape or not a.flags.c_contiguous: raise ValueError("foreground index grid mismatch")
        if mode=="class":
            if not self.classes: raise ValueError("class index required")
            k=int(rng.choice(sorted(self.classes)))
            cum=self.classes[k]
        elif mode=="voxel":
            k=None; cum=self.foreground
        else: raise ValueError("unknown foreground mode")
        rank=int(rng.integers(0,int(cum[-1])))
        i=int(np.searchsorted(cum,rank,side="right"))
        local=rank-(int(cum[i-1]) if i else 0)
        chunk=a.reshape(-1)[i*self.block:(i+1)*self.block]
        matches=np.flatnonzero(chunk if k is None else chunk==k)
        if len(matches)!=int(cum[i])-(int(cum[i-1]) if i else 0):
            raise ValueError("foreground index differs from label block")
        return int(i*self.block+matches[local])

def iter_patches(image,labels,spacing,policy,rng,*,validation,index=None):
    """Same draws for cached and decoded arrays given the same seed/policy."""
    a=np.asarray(image); b=np.asarray(labels)
    if a.shape!=b.shape or a.ndim!=3 or not b.flags.c_contiguous:
        raise ValueError("aligned contiguous patch labels required")
    shape=np.asarray(a.shape); size=np.asarray(policy["patch_size"])
    if size.shape!=(3,) or np.any(size<1) or np.any(size>shape):
        raise ValueError("case is smaller than requested patch; explicitly preprocess")
    if policy["loss"]["kind"]=="vascular" and policy["loss"].get("topology_weight",.3)>0:
        if max(spacing)/min(spacing)>1.2: raise ValueError("topology loss requires near-isotropic patches")
    mode=policy.get("foreground_sampling","voxel")
    if mode not in ("voxel","class"): raise ValueError("invalid foreground sampling")
    use_fg=not validation and policy["foreground_fraction"]>0
    if use_fg and index is None:
        index=ForegroundIndex.build(b,by_class=mode=="class")
    for _ in range(policy["patches_per_case"]):
        if use_fg and rng.random()<policy["foreground_fraction"]:
            center=np.array(np.unravel_index(index.draw(b,rng,mode=mode),a.shape))
            start=np.clip(center-size//2,0,shape-size)
        else:
            start=np.array([rng.integers(0,n-m+1) for n,m in zip(shape,size)])
        sl=tuple(slice(int(i),int(i+j)) for i,j in zip(start,size))
        x=(a[sl].astype(np.float32)-policy["mean"])/policy["std"]
        y=b[sl].astype(np.int64)
        yield np.ascontiguousarray(x[None,None]),np.ascontiguousarray(y[None])
