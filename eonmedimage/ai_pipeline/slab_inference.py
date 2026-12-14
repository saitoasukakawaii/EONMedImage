"""Bounded, disk-backed native-grid sliding-window argmax inference.

Uniform overlap averaging, not MONAI Gaussian weighting. Accumulation is
FP32 on a local scratch mmap. No implicit precision or device fallback.
"""
import itertools
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ..core.image import ImageVolume
from .contracts import resolve_device


def _starts(n,r,overlap):
    step=max(1,int(r*(1-overlap)))
    result=list(range(0,n-r+1,step))
    if result[-1]!=n-r:
        result.append(n-r)
    return result


def _layout(shape,roi,overlap):
    padded=tuple(max(n,r) for n,r in zip(shape,roi))
    offset=tuple((n-m)//2 for n,m in zip(padded,shape))
    starts=[_starts(n,r,overlap) for n,r in zip(padded,roi)]
    return offset,starts


def _region(start,roi,offset,shape):
    lo=[max(s,o) for s,o in zip(start,offset)]
    hi=[min(s+r,o+n) for s,r,o,n in zip(start,roi,offset,shape)]
    native=tuple(slice(a-o,b-o) for a,b,o in zip(lo,hi,offset))
    window=tuple(slice(a-s,b-s) for a,b,s in zip(lo,hi,start))
    return native,window


def infer(image,model,*,classes,roi_size,mean,std,device,precision,overlap,
          batch_windows,slab_depth,scratch,max_disk_bytes,max_host_bytes,max_windows):
    import torch
    if (not isinstance(image,ImageVolume) or image.kind!="intensity"
            or type(classes) is not int or not 2<=classes<=256
            or not isinstance(roi_size,(list,tuple)) or len(roi_size)!=3
            or any(type(v) is not int or v<1 for v in roi_size)
            or precision not in ("fp32","bf16","fp16")
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in (mean,std,overlap))
            or std<=0 or not 0<=overlap<1
            or any(type(v) is not int or v<1 for v in (batch_windows,slab_depth,max_disk_bytes,max_host_bytes,max_windows))):
        raise ValueError("explicit bounded inference policy required")
    roi=tuple(roi_size)
    device=resolve_device(device)
    if precision=="fp16" and not device.startswith("cuda:"):
        raise ValueError("CPU FP16 unsupported")
    if precision=="bf16" and device.startswith("cuda:"):
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA BF16 unsupported")
    offset,starts=_layout(image.shape,roi,overlap)
    windows=math.prod(map(len,starts))
    if windows>max_windows:
        raise ValueError("window work budget exceeded")
    vox=math.prod(image.shape); patch=math.prod(roi)
    slab=min(slab_depth,image.shape[0])*image.shape[1]*image.shape[2]
    disk=4*classes*vox+8192
    # Account for input/output arrays, batch input/logit copies, and
    # slab reduction working arrays. OS page cache, model weights and
    # backend allocations are not part of this working-array estimate.
    host=image.data.nbytes+8*vox+batch_windows*patch*(12+8*classes)+slab*(8*classes+16)
    if host>max_host_bytes:
        raise ValueError("estimated host working arrays exceed budget")
    scratch=Path(scratch)
    if scratch.is_symlink() or not scratch.is_dir():
        raise ValueError("explicit existing local scratch directory required")
    if disk>max_disk_bytes or disk>shutil.disk_usage(scratch).free:
        raise ValueError("disk accumulation exceeds scratch budget")
    model=model.to(device).eval()
    dtype=torch.bfloat16 if precision=="bf16" else torch.float16
    result=np.empty(image.shape,np.uint32)
    with tempfile.TemporaryDirectory(prefix=".eon-infer-",dir=scratch) as tmp:
        acc=np.lib.format.open_memmap(Path(tmp)/"sum.npy",mode="w+",dtype=np.float32,
                                      shape=(classes,*image.shape))
        for i in range(0,image.shape[0],slab_depth):
            acc[:,i:i+slab_depth]=0.
        iterator=iter(itertools.product(*starts))
        batches=0
        with torch.inference_mode():
            while True:
                positions=list(itertools.islice(iterator,batch_windows))
                if not positions:
                    break
                x=np.zeros((len(positions),1,*roi),np.float32)
                regions=[]
                for i,start in enumerate(positions):
                    native,window=_region(start,roi,offset,image.shape)
                    values=(image.data[native].astype(np.float64)-mean)/std
                    values=values.astype(np.float32)
                    if not np.isfinite(values).all():
                        raise ValueError("nonfinite normalized window")
                    x[(i,0,*window)]=values
                    regions.append((native,window))
                with torch.autocast(device_type=torch.device(device).type,
                                    enabled=precision!="fp32",dtype=dtype):
                    y=model(torch.from_numpy(x).to(device))
                if (not isinstance(y,torch.Tensor) or tuple(y.shape)!=(len(positions),classes,*roi)
                        or not y.is_floating_point()):
                    raise ValueError("invalid native window logits")
                y=y.float().cpu().numpy()
                if not np.isfinite(y).all():
                    raise ValueError("nonfinite native window logits")
                for i,(native,window) in enumerate(regions):
                    acc[(slice(None),*native)]+=y[(i,slice(None),*window)]
                batches+=1
        # Each native voxel is covered by at least one planned window;
        # dividing by the same positive count for every class would not
        # change argmax. Avoid a second full-size weight/count mmap.
        for i in range(0,image.shape[0],slab_depth):
            z=acc[:,i:i+slab_depth]
            if not np.isfinite(z).all():
                raise ValueError("nonfinite accumulated logits")
            result[i:i+slab_depth]=z.argmax(0).astype(np.uint32)
        acc.flush(); del acc
    return image.with_data(result,"label"),{"windows":windows,"batches":batches,
        "estimated_host_working_bytes":host,"estimated_scratch_bytes":disk,
        "precision":precision,"scope":"uniform overlap FP32 logit-sum argmax; no peak allocator or performance guarantee"}
