"""Small real 3D encoder-decoder with multiresolution skip connections."""
import torch
from torch import nn
from torch.nn import functional as F

def _block(cin,cout):
    return nn.Sequential(nn.Conv3d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(1,cout),nn.GELU(),
                         nn.Conv3d(cout,cout,3,padding=1,bias=False),nn.GroupNorm(1,cout),nn.GELU())

class PatchUNet3D(nn.Module):
    def __init__(self,classes,channels=8,depth=2):
        super().__init__()
        if type(classes)is not int or classes<2 or type(channels)is not int or not 4<=channels<=64 or type(depth)is not int or not 1<=depth<=3:
            raise ValueError("explicit bounded 3D U-Net architecture required")
        widths=[channels*2**i for i in range(depth+1)]
        self.stem=_block(1,widths[0])
        self.down=nn.ModuleList([nn.Sequential(nn.Conv3d(a,b,3,stride=2,padding=1),_block(b,b)) for a,b in zip(widths[:-1],widths[1:])])
        self.up=nn.ModuleList([_block(a+b,a) for a,b in reversed(list(zip(widths[:-1],widths[1:])))])
        self.out=nn.Conv3d(widths[0],classes,1)
    def forward(self,x):
        features=[self.stem(x)]
        for down in self.down: features.append(down(features[-1]))
        y=features[-1]
        for i,up in enumerate(self.up):
            skip=features[-2-i]
            y=F.interpolate(y,size=skip.shape[2:],mode="trilinear",align_corners=False)
            y=up(torch.cat((y,skip),dim=1))
        return self.out(y)
