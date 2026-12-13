"""External nnU-Net trainer; tested contract: scalar 3D TL/FL classes.

Only full-resolution logits receive the topology loss. Coarser supervision
keeps CE + Dice. Fail closed for regions, ignore labels, DDP or unsupported
label vocabulary. Requires upstream external-trainer discovery support.
"""
import numpy as np
import torch
from torch import nn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from eonmedimage.ai_pipeline.vascular_loss import vascular_loss

class EONDeepSupervisionLoss(nn.Module):
    def forward(self,outputs,targets):
        if isinstance(outputs,torch.Tensor): outputs=[outputs]; targets=[targets]
        if not isinstance(targets,(list,tuple)) or len(outputs)!=len(targets) or not len(outputs):
            raise ValueError("paired nnU-Net outputs/targets required")
        weight=[.5**i for i in range(len(outputs))]
        total=0.
        for i,(x,y,w) in enumerate(zip(outputs,targets,weight)):
            if x.ndim!=5 or x.shape[1]!=3 or y.ndim!=5 or y.shape[1]!=1:
                raise ValueError("expected scalar three-class 3D nnU-Net output")
            # Cast for AMP: float32 morphology/reductions avoid FP16 overflow.
            total=total+w*vascular_loss(x.float(),y[:,0].long(),vessel_ids=(1,2),
                                      topology_weight=.3 if i==0 else 0.,iterations=3)
        return total/sum(weight)

class nnUNetTrainerEONTopology(nnUNetTrainer):
    def _build_loss(self):
        if self.is_ddp or self.label_manager.has_regions or self.label_manager.ignore_label is not None or self.label_manager.num_segmentation_heads!=3:
            raise ValueError("EON topology trainer requires single-device scalar background/TL/FL")
        spacing=np.asarray(self.configuration_manager.spacing,float)
        if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0) or max(spacing)/min(spacing)>1.2:
            raise ValueError("topology trainer requires near-isotropic 3D plans (ratio <= 1.2)")
        return EONDeepSupervisionLoss()
