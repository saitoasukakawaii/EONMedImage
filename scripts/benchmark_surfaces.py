"""Synthetic surface measurements with topology and numerical checks."""
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from eonmedimage import backend, reconstruction as rec, ImageVolume
from eonmedimage.vascular import branch_ports


def compare(name,fn,check):
    results,times = [],[]
    for impl in (None,backend._load("cpp")):
        with patch.object(rec,"native",impl),patch.object(branch_ports,"native",impl):
            results.append(fn())
            elapsed = []
            for _ in range(5):
                start = perf_counter()
                fn()
                elapsed.append(perf_counter()-start)
            times.append(1000*median(elapsed))
    check(*results)
    print(f"{name}  Python {times[0]:.2f} ms  cpp {times[1]:.2f} ms  {times[0]/times[1]:.2f}x")


def same_mesh(a,b):
    np.testing.assert_array_equal(a.faces,b.faces)
    np.testing.assert_allclose(a.points,b.points,rtol=1e-13,atol=1e-13)


def same_cut(a,b):
    assert len(a.boundary_loops())==len(b.boundary_loops())==1
    np.testing.assert_allclose(a.quality()["area_mm2"],b.quality()["area_mm2"],rtol=1e-6)


def same_cap(a,b):
    assert len(a[0])==len(b[0]) and set(a[0].ravel())==set(b[0].ravel())
    np.testing.assert_allclose(a[1],b[1],rtol=1e-12)


def main():
    x,y,z = np.ogrid[-64:64,-64:64,-64:64]
    volume = ImageVolume(x*x+y*y+z*z<=32**2,kind="mask")
    mesh = rec.mask_to_surface(volume)
    origin,normal = np.array([64.,64.,64.17]),np.array([1.,1.,1.])
    normal /= np.linalg.norm(normal)
    cut = rec.clip_plane(mesh,origin,normal)
    loop, = cut.boundary_loops()
    print(len(mesh.faces),"faces and",len(loop),"rim vertices")
    compare("Reconstruction",lambda:rec.mask_to_surface(volume),same_mesh)
    compare("Clip",lambda:rec.clip_plane(mesh,origin,normal),same_cut)
    compare("Three cycles",lambda:rec.smooth_surface(cut,3),same_mesh)
    compare("Cap",lambda:branch_ports._cap(cut,loop,-normal),same_cap)


if __name__=="__main__":
    main()
