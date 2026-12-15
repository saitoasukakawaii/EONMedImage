"""Same-input two-target benchmark. Run after installing the native wheel."""
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from eonmedimage import ImageVolume, Spatial, backend
from eonmedimage.vascular import paths


def measure(impl, mask, seeds):
    with patch.object(paths,"native",impl):
        def run():
            return paths.image_paths(mask,seeds[0],seeds[1:])
        result = run()
        times = []
        for _ in range(5):
            start = perf_counter()
            run()
            times.append(perf_counter()-start)
        return result,1000*median(times)


def cost(p):
    w = p.radii**-2
    return np.sum(.5*(w[:-1]+w[1:])*np.linalg.norm(np.diff(p.points,axis=0),axis=1))


def main():
    native = backend._load("cpp")
    grid = Spatial(spacing=[.6,.6,1.])
    x,y,z = np.ogrid[:128,:128,:128]
    offsets = np.maximum(z-64,0)*.625
    tube = ((abs(x-64)-offsets)**2+(y-64)**2<=9**2) & (z>=4) & (z<=123)
    mask = ImageVolume(tube,grid,"mask")
    seeds = grid.world([[64,64,10],[34,64,112],[94,64,112]])
    ref,py_ms = measure(None,mask,seeds)
    actual,cpp_ms = measure(native,mask,seeds)
    assert len(actual)==len(ref)==2
    for a,b in zip(ref,actual):
        np.testing.assert_allclose(a.points[[0,-1]],b.points[[0,-1]])
        np.testing.assert_allclose(cost(a),cost(b),rtol=1e-12)
    print(f"128³ Y mask, two routes: python {py_ms:.2f} ms, cpp {cpp_ms:.2f} ms, {py_ms/cpp_ms:.2f}x")


if __name__=="__main__":
    main()
