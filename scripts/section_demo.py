"""Create synthetic curved masks and a reviewed fixture in a new directory."""
import json
from pathlib import Path
import sys

import numpy as np

from eonmedimage import ImageVolume, Spatial
from eonmedimage.io.volume import write_volume


def generate(root):
    root.mkdir()
    spatial = Spatial([-20,-20,0], [.5,.5,1])
    x,y,z = np.ogrid[-20:20.5:.5,-20:20.5:.5,0:61]
    u = x - 3*np.sin(z/15)
    inside = u**2+y**2 <= (7+np.sin(z/10))**2
    wall = -1+np.sin(z/8)
    masks = dict(true_lumen=inside & (u<wall-.3), false_lumen=inside & (u>wall+.3),
                 flap=inside & (np.abs(u-wall)<=.3))
    for name, data in masks.items():
        write_volume(ImageVolume(data,spatial,"mask"),root/(name+".npz"))
    labels = sum(masks[name].astype(np.uint8)*value for name,value in
                 (("true_lumen",1),("false_lumen",2),("flap",4)))
    write_volume(ImageVolume(labels,spatial,"label"),root/"labels.npz")
    points = [[3*np.sin(k/15),0,k] for k in range(5,56)]
    paths = dict(coordinate_system="LPS",units="mm",paths=[dict(points=points)])
    spec = dict(masks={k:k+".npz" for k in masks}, paths="paths.json",path_index=0,
                half_width_mm=10.,sample_step_mm=.25,reviewed=True)
    for name, value in (("paths",paths),("spec",spec)):
        (root/(name+".json")).write_text(json.dumps(value,indent=2),encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
