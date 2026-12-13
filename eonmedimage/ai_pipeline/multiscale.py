"""Small optional PyTorch anisotropy-aware 3D multi-scale research model.

No pretrained weights. The network is a training baseline, not a validated
specialist. All output logits retain the input grid.
"""
import torch
from torch import nn

class VascularMultiScaleNet(nn.Module):
    def __init__(self,classes,channels=16,*,input_channels=1,dilations=(1,2,4),thin_head=False):
        super().__init__()
        if type(classes)is not int or classes<2 or type(channels)is not int or channels<4 or type(input_channels)is not int or input_channels<1 or not dilations or any(type(d)is not int or d<1 for d in dilations) or type(thin_head)is not bool:
            raise ValueError("invalid explicit architecture")
        self.stem=nn.Sequential(nn.Conv3d(input_channels,channels,3,padding=1),nn.GroupNorm(1,channels),nn.GELU())
        self.branches=nn.ModuleList([nn.Sequential(nn.Conv3d(channels,channels,3,padding=d,dilation=d),
                          nn.GroupNorm(1,channels),nn.GELU()) for d in dilations])
        self.fuse=nn.Sequential(nn.Conv3d(channels*(len(dilations)+1),channels,1),nn.GroupNorm(1,channels),nn.GELU())
        self.head=nn.Conv3d(channels,classes,1)
        # Optional high-resolution residual logits; thin supervision is supplied separately.
        self.detail=nn.Sequential(nn.Conv3d(channels,channels,(1,3,3),padding=(0,1,1)),
                                  nn.GELU(),nn.Conv3d(channels,classes,1)) if thin_head else None
    def forward(self,x):
        stem=self.stem(x)
        y=self.fuse(torch.cat([stem,*[m(stem) for m in self.branches]],dim=1))+stem
        logits=self.head(y)
        if self.detail is not None: logits=logits+self.detail(stem)
        return logits
