"""Typed local model contracts; optional dependencies are loaded only on demand."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from ..core.image import ImageVolume
from ..exchange.bundle import digest

def fingerprint(volume):
    if not isinstance(volume, ImageVolume):
        raise TypeError("ImageVolume required")
    a = np.ascontiguousarray(volume.data.astype(volume.data.dtype.newbyteorder("<"), copy=False))
    h = hashlib.sha256()
    h.update(json.dumps({"kind": volume.kind, "shape": a.shape, "dtype": a.dtype.str,
                         "spatial": volume.spatial.to_dict()}, sort_keys=True,
                        separators=(",", ":"), allow_nan=False).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()

def inventory_digest(root):
    """Hash every regular file in a trusted, immutable model directory."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("model root must be a real directory")
    entries = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError("symlinks are not permitted in the model inventory")
        if p.is_file():
            entries.append((p.relative_to(root).as_posix(), digest(p)))
        elif not p.is_dir():
            raise ValueError("non-regular model asset")
    if not entries:
        raise ValueError("empty model inventory")
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()

@dataclass(frozen=True)
class ModelSpec:
    backend: str
    model_id: str
    revision: str
    asset_sha256: str
    modality: str
    labels: tuple
    required: tuple = ()
    def __post_init__(self):
        if not all(isinstance(v,str) and v.strip() for v in (self.backend,self.model_id,self.revision,self.modality)):
            raise ValueError("backend/model/revision/modality required")
        if not isinstance(self.asset_sha256,str) or not re.fullmatch(r"[0-9a-f]{64}", self.asset_sha256):
            raise ValueError("explicit SHA256 identity required")
        if self.modality not in ("CT_BODY","MRI_BODY","MRI_BRAIN"):
            raise ValueError("explicit supported modality required")
        for k in ("labels","required"):
            v = tuple(getattr(self,k))
            if any(type(x) is not int or not 0 < x <= 2**32-1 for x in v) or len(set(v)) != len(v):
                raise ValueError("unique positive uint32 label IDs required")
            object.__setattr__(self,k,v)
        if not self.labels or not set(self.required) <= set(self.labels):
            raise ValueError("required classes must belong to declared foreground labels")
    def to_dict(self):
        return {"backend":self.backend,"model_id":self.model_id,"revision":self.revision,
                "asset_sha256":self.asset_sha256,"modality":self.modality,
                "labels":list(self.labels),"required":list(self.required)}

def normalize_device(device):
    if device=="cpu": return device
    if not isinstance(device,str) or not re.fullmatch(r"cuda(?::[0-9]+)?",device):
        raise ValueError("choose cpu or an explicit CUDA device")
    return "cuda:"+str(int(device.split(":")[1]) if ":" in device else 0)

def resolve_device(device):
    device=normalize_device(device)
    if device=="cpu": return device
    import torch
    idx=int(device.split(":")[1])
    if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
        raise RuntimeError("requested CUDA device unavailable; no silent fallback")
    return f"cuda:{idx}"

def aligned(reference, labels):
    if not isinstance(labels,ImageVolume) or labels.kind != "label":
        raise ValueError("backend must produce integer label volume")
    if labels.shape != reference.shape or not labels.spatial.same(reference.spatial):
        raise ValueError("prediction must preserve the source LPS grid")
    return reference.with_data(labels.data,"label")

class Registry:
    """Adapters bind to one ModelSpec, and enforce identity before execution."""
    def __init__(self):
        self._backends = {}
    def register(self, name, factory, *, device_resolver=resolve_device):
        if not isinstance(name,str) or not name or name in self._backends or not callable(factory):
            raise ValueError("unique callable backend required")
        if not callable(device_resolver): raise ValueError('device resolver must be callable')
        self._backends[name] = (factory,device_resolver)
    def run(self, volume, spec, *, device="cpu", **config):
        if not isinstance(spec,ModelSpec) or volume.kind != "intensity":
            raise ValueError("intensity and ModelSpec required")
        adapter,device_resolver = self._backends[spec.backend]
        out = aligned(volume,adapter(volume,spec,device=device_resolver(device),**config))
        observed = set(map(int,np.unique(out.data))) - {0}
        if not observed <= set(spec.labels) or not set(spec.required) <= observed or not observed:
            raise ValueError("empty prediction, unexpected labels or required labels missing")
        return out


def numeric_image_fingerprint(volume,chunk_voxels=1_000_000):
    """Dtype-independent numeric duplicate check, bounded conversion memory.

    Convert numeric values to float64 in chunks. For image types with
    integers above 2**53 the conversion can conflate distinct values;
    conservatively reject such inputs instead of claiming exact identity.
    """
    if volume.kind!="intensity" or type(chunk_voxels)is not int or chunk_voxels<1:
        raise ValueError("intensity volume and positive chunk size required")
    h=hashlib.sha256()
    h.update(json.dumps({"shape":volume.shape,"spatial":volume.spatial.to_dict()},sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    flat=np.ravel(volume.data,order="C")
    for start in range(0,flat.size,chunk_voxels):
        chunk=flat[start:start+chunk_voxels]
        if chunk.dtype.kind in "ui" and np.any((chunk>2**53)|(chunk<-(2**53))):
            raise ValueError("integer intensity exceeds exact float64 representation")
        data=chunk.astype("<f8",copy=True)
        data[data==0]=0.0
        h.update(memoryview(data).cast("B"))
    return h.hexdigest()
