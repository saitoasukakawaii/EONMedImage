"""Bounded ordered host prefetch and optional pinned CUDA copy stream.

The loader is called in order on a single worker. This is an opt-in
runtime primitive, not a change to any existing frozen trainer.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np


@contextmanager
def ordered_batches(indices,loader,*,depth,max_batch_bytes,pin=False):
    """At most depth queued batches plus the batch held by the caller."""
    import torch
    if (type(depth) is not int or not 0<=depth<=8 or type(max_batch_bytes) is not int
            or max_batch_bytes<1 or type(pin) is not bool or not callable(loader)):
        raise ValueError("explicit bounded prefetch policy required")
    if pin and not torch.cuda.is_available():
        raise ValueError("pinned CUDA transfer requires CUDA runtime")
    def load(i):
        a,b=loader(i)
        if (not isinstance(a,np.ndarray) or not isinstance(b,np.ndarray)
                or a.dtype!=np.float32 or b.dtype!=np.int64
                or a.ndim!=5 or b.shape!=(a.shape[0],*a.shape[2:])
                or not a.flags.c_contiguous or not b.flags.c_contiguous
                or a.nbytes+b.nbytes>max_batch_bytes or not np.isfinite(a).all()):
            raise ValueError("invalid or over-budget host batch")
        x,y=torch.from_numpy(a),torch.from_numpy(b)
        return (x.pin_memory(),y.pin_memory()) if pin else (x,y)
    source=iter(indices)
    if depth==0:
        yield (load(i) for i in source)
        return
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix="eon-prefetch") as pool:
        pending=deque()
        def fill():
            while len(pending)<depth:
                try:
                    i=next(source)
                except StopIteration:
                    break
                pending.append(pool.submit(load,i))
        def iterate():
            fill()
            while pending:
                pair=pending.popleft().result()
                fill()
                yield pair
        try:
            yield iterate()
        finally:
            for future in pending:
                future.cancel()


def device_batches(batches,device,*,async_copy):
    """Use a separate copy stream and at most one prefetched device batch."""
    import torch
    device=torch.device(device)
    if type(async_copy) is not bool or (async_copy and device.type!="cuda"):
        raise ValueError("async copy explicitly requires CUDA")
    if not async_copy:
        for x,y in batches:
            yield x.to(device),y.to(device)
        return
    stream=torch.cuda.Stream(device=device)
    source=iter(batches)
    pending=None
    def enqueue():
        try:
            host=next(source)
        except StopIteration:
            return None
        if not all(t.is_pinned() for t in host):
            raise ValueError("async copy requires pinned host batches")
        with torch.cuda.stream(stream):
            out=tuple(t.to(device,non_blocking=True) for t in host)
            event=torch.cuda.Event()
            event.record(stream)
        return host,out,event
    pending=enqueue()
    try:
        while pending is not None:
            host,out,event=pending
            current=torch.cuda.current_stream(device)
            current.wait_event(event)
            for tensor in out:
                tensor.record_stream(current)
            pending=enqueue()
            yield out
            # Retain the source until its DMA has completed. This event
            # precedes compute on current, so normally already completes.
            event.synchronize()
            del host
    finally:
        stream.synchronize()
