"""Manufactured bifurcation for the local centerline editor."""
from pathlib import Path
import sys
import numpy as np
from eonmedimage import ImageVolume, Spatial
from eonmedimage.io.volume import write_volume


def generate(root):
    root.mkdir()
    grid = Spatial([-30,-10,0],[1,1,1])
    points = np.indices((61,21,61)).transpose(1,2,3,0)
    xyz = grid.world(points)
    mask = np.zeros(xyz.shape[:3],bool)
    joint = np.array([0,0,28])
    for end in ([0,0,5],[-22,0,53],[22,0,53]):
        d = np.asarray(end)-joint
        t = np.clip((xyz-joint) @ d / (d @ d),0,1)
        mask |= np.linalg.norm(xyz-joint-t[...,None]*d,axis=-1)<=4
    write_volume(ImageVolume(mask.astype(np.uint8),grid,"label"),root/"branches.npz")


if __name__=="__main__":
    generate(Path(sys.argv[1]))
