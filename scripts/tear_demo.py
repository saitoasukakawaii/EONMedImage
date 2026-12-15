"""Synthetic two-opening fixture with anisotropic spacing, in LPS mm."""
import json
from pathlib import Path
import sys
import numpy as np
from eonmedimage import Spatial, ImageVolume
from eonmedimage.io.volume import write_volume


def generate(root):
    root.mkdir()
    spatial = Spatial([-10,-10,0],[.5,.5,1.])
    x,y,z = np.ogrid[-20:21,-20:21,0:61]
    tube = (x*x+y*y <= 16**2) & (z>0) & (z<60)
    masks = dict(tl=tube & (x<-1),fl=tube & (x>1),
                 proximal=(abs(x)<=1)&(abs(y)<=5)&(abs(z-18)<=3),
                 distal=(abs(x)<=1)&((y/5)**2+((z-44)/2)**2<=1))
    intensity = np.where(tube, 280 + 3*x - y + z, -150).astype(np.int16)
    write_volume(ImageVolume(intensity,spatial),root/"intensity.npz")
    edge = np.where((abs(y)<=4)&(abs(z-18)<=3)&(abs(x)<=1), 420, 50).astype(np.int16)
    write_volume(ImageVolume(edge,spatial),root/"edge.npz")
    for name,data in masks.items():
        write_volume(ImageVolume(data,spatial,"mask"),root/(name+".npz"))
    paths = dict(coordinate_system="LPS",units="mm",paths=[dict(points=[[-4,0,2],[-4,0,58]])])
    spec = dict(coordinate_system="LPS",units="mm",true_lumen="tl.npz",false_lumen="fl.npz",
                tears={"Proximal":"proximal.npz","Distal":"distal.npz"},
                paths="paths.json",path_index=0,reviewed=True)
    for name,obj in (("spec",spec),("paths",paths)):
        (root/(name+".json")).write_text(json.dumps(obj,indent=2),encoding="utf-8")


if __name__=="__main__":
    generate(Path(sys.argv[1]))
