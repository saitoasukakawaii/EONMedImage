"""Research-only raw prediction path for native nnU-Net reference comparison."""
import numpy as np
from .contracts import ModelSpec,aligned,resolve_device

class RawNNUNetEvidenceBackend:
    """Retain actual empty/missing-class predictions for independent scoring.

    Unlike the production Registry, this permits known-label predictions
    with missing foreground classes. The evidence quality gate then fails
    explicitly with zero Dice. Never synthesize a mask after runtime failure.
    """
    def run(self,volume,spec,*,device="cpu",**config):
        from .adapters import nnunet
        if not isinstance(spec,ModelSpec) or spec.backend!="nnunet" or volume.kind!="intensity":
            raise ValueError("explicit native nnU-Net research contract required")
        pred=aligned(volume,nnunet(volume,spec,device=resolve_device(device),**config))
        if not set(map(int,np.unique(pred.data)))<={0,*spec.labels}:
            raise ValueError("native prediction contains unknown labels")
        return pred
