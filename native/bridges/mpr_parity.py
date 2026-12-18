"""Compare an installed C SDK with the Python MPR reference on synthetic volumes.

Run from the checkout with python -m native.bridges.mpr_parity <install-prefix>.
"""
import argparse
import ctypes as ct
import math
import os
from pathlib import Path
import sys

import numpy as np


def load_mpr(prefix):
    name = {"win32": "eonmed.dll", "darwin": "libeonmed.dylib"}.get(
        sys.platform, "libeonmed.so")
    paths = [prefix / directory / name for directory in ("bin", "lib", "lib64")]
    library = next((p for p in paths if p.is_file()), None)
    if library is None:
        raise FileNotFoundError(f"Cannot find installed {name} under {prefix}")
    mpr = ct.CDLL(str(library.resolve())).eonmed_mpr_f64
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    labels = ct.POINTER(ct.c_uint64)  # Both label buffers are nullable.
    shape = ct.POINTER(ct.c_size_t)
    mask = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS", "WRITEABLE"))
    mpr.argtypes = [doubles, ct.c_size_t, labels, ct.c_size_t, shape,
                    doubles, doubles, doubles, doubles, ct.c_size_t, ct.c_double,
                    doubles, mask, labels, ct.c_size_t]
    mpr.restype = ct.c_int
    return mpr


def compare(mpr, name, shape, grid, center_xyz, basis, width, step, expected_indices=None):
    from eonmedimage import ImageVolume
    from eonmedimage.mpr import reformat

    x, y, z = np.indices(shape, dtype=np.float64)
    image = ImageVolume(x*x + 0.75*y*z - 3*y + 5*z - 11, grid)
    # Unique high IDs expose voxel order errors and conversions via float64.
    ids = np.uint64(2**64 - 1) - np.arange(image.data.size, dtype=np.uint64).reshape(shape)
    labels = ImageVolume(ids, grid, "label")
    center = grid.world(center_xyz)
    inverse = np.ascontiguousarray(np.linalg.inv(grid.matrix))
    basis = np.ascontiguousarray(basis, dtype=np.float64)
    n = max(1, math.ceil(width / step))
    side = 2*n + 1
    uint64_ptr = ct.POINTER(ct.c_uint64)
    for overlay in (None, labels):
        context = f"{name}, labels={overlay is not None}"
        expected = reformat(image, center, half_width_mm=width, pixel_step_mm=step,
                            mode="plane", basis_lps=basis, overlay=overlay)
        out = np.full((side, side), np.inf)
        valid = np.full(out.shape, 255, dtype=np.uint8)
        tags = None if overlay is None else np.full(out.shape, 17, dtype=np.uint64)
        code = mpr(image.data, image.data.size,
                   None if overlay is None else overlay.data.ctypes.data_as(uint64_ptr),
                   0 if overlay is None else overlay.data.size,
                   (ct.c_size_t * 3)(*shape), grid.origin, inverse, center, basis,
                   n, step, out, valid,
                   None if tags is None else tags.ctypes.data_as(uint64_ptr), out.size)
        if code:
            raise RuntimeError(f"{context}: eonmed_mpr_f64 returned {code}")
        np.testing.assert_array_equal(valid, expected["valid"][0], err_msg=context)
        np.testing.assert_allclose(out, expected["intensity"][0], rtol=1e-12,
                                   atol=1e-12, equal_nan=True, err_msg=context)
        if tags is not None:
            np.testing.assert_array_equal(tags, expected["overlay"][0], err_msg=context)
            if expected_indices is not None:
                np.testing.assert_array_equal(tags, ids[expected_indices], err_msg=context)
    print(f"{name}: {valid.sum()}/{out.size} valid pixels, with and without labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    mpr = load_mpr(parser.parse_args().prefix)
    # Keep the reference independent even when the extension is installed.
    os.environ["EONMEDIMAGE_BACKEND"] = "python"
    from eonmedimage import Spatial
    from eonmedimage.mpr import rotation_basis

    direction = rotation_basis([23, -17, 9]) @ np.diag([-1., 1., 1.])
    grid = Spatial([12, -5, 30], [.8, 1.3, 2.1], direction)
    compare(mpr, "reflected oblique", (17, 13, 9), grid, [8, 6, 4],
            rotation_basis([31, 11, -16]), 9.3, .5)
    compare(mpr, "voxel centers", (5, 5, 3), Spatial(), [2, 2, 2], np.eye(3), 2, 1)
    compare(mpr, "half-voxel ties", (5, 4, 3), Spatial(), [1.5, 1.5, .5], np.eye(3), 2, .5)
    compare(mpr, "single slice", (1, 5, 4), Spatial(), [0, 2, 2], np.eye(3), 2, 1)
    compare(mpr, "tolerated boundary", (5, 4, 1), Spatial(), [2, 1, -1e-14], np.eye(3), .2, 1)
    compare(mpr, "upper corner", (5, 4, 1), Spatial(), [4+1e-14, 3+1e-14, 1e-14], np.eye(3), 1, 1)
    compare(mpr, "outside", (5, 4, 1), Spatial(), [2, 1, -1e-7], np.eye(3), 1, 1)
    # Plane and image axes coincide in world space. The inverse transform
    # should recover half-step columns and the same Z label for every pixel.
    basis = rotation_basis([23, -17, 9])
    tilted = Spatial([12, -5, 30], [.8, 1.3, 2.1], basis)
    offsets = np.arange(-8, 9)
    ix = 8 + (offsets + 1) // 2
    iy = 6 + (8*offsets + 13) // 26  # round(4*offsets / 13)
    for delta, iz in ((0., 5), (-1e-7, 4), (1e-7, 5)):
        compare(mpr, f"tilted half-voxel {delta:+g}", (17, 13, 9), tilted,
                [8, 6, 4.5+delta], basis, 3., .4, (ix[None, :], iy[:, None], iz))


if __name__ == "__main__":
    main()
