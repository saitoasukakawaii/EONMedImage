"""Bounded GPU sliding-window inference with CPU output accumulation."""
import numpy as np
from .contracts import resolve_device
from ..core.image import ImageVolume

def streaming_infer(image,model,*,classes,roi_size,mean,std,device="cpu",overlap=.25,max_host_bytes=4_000_000_000):
    import torch
    from monai.inferers import sliding_window_inference
    if image.kind!="intensity" or type(classes)is not int or classes<2 or len(roi_size)!=3 or any(type(v)is not int or v<1 for v in roi_size):
        raise ValueError("explicit class count and patch size required")
    if not np.isfinite([mean,std,overlap]).all() or std<=0 or not 0<=overlap<1 or type(max_host_bytes)is not int or max_host_bytes<1:
        raise ValueError("invalid preprocessing/memory policy")
    # Conservative lower bound incl. padded CPU logits, count map, input,
    # argmax and copy overhead. Not a full peak host allocator guarantee.
    vox=int(np.prod(np.maximum(image.shape,roi_size),dtype=np.int64))
    estimate=vox*(8*classes+32)
    if estimate>max_host_bytes: raise ValueError("estimated host memory exceeds configured budget")
    device=resolve_device(device)
    x=torch.from_numpy(((image.data.astype(np.float32)-mean)/std)[None,None])
    model=model.to(device).eval()
    with torch.inference_mode():
        logits=sliding_window_inference(x,tuple(roi_size),1,model,overlap=overlap,
                                        sw_device=torch.device(device),device=torch.device("cpu"))
        if not isinstance(logits,torch.Tensor) or tuple(logits.shape)!=(1,classes,*image.shape) or not torch.isfinite(logits).all():
            raise ValueError("invalid stitched logits")
        labels=logits.argmax(dim=1)[0].numpy().astype(np.uint32)
    return ImageVolume(labels,image.spatial,"label")
