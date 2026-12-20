"""Time physical volume resampling and exact label transfer on a synthetic crossing."""
import json
import platform
from statistics import median
from time import perf_counter
import tracemalloc
from unittest.mock import patch

import numpy as np
import scipy
from scipy.ndimage import affine_transform

from eonmedimage import ImageVolume, Spatial, backend, mpr, preprocessing, registration
from examples.slab_demo import phantom

LABEL_IDS = np.array([0, 2**63+19, 2**63+23], dtype=np.uint64)


def _previous_linear(image, spacing):
    """Earlier SciPy path including the float64 source copy and immutable output."""
    grid = Spatial(image.spatial.origin, spacing, image.spatial.direction)
    extent = (np.array(image.shape)-1)*image.spatial.spacing
    shape = tuple(np.floor(extent/grid.spacing + 1e-9).astype(int)+1)
    matrix = np.linalg.solve(image.spatial.matrix, grid.matrix)
    offset = image.spatial.index(grid.origin)
    data = affine_transform(image.data.astype(float), matrix, offset, output_shape=shape,
                            order=1, mode="constant", cval=0)
    return ImageVolume(data, grid)


def compare(cpp, compute, previous=None):
    runs = {"python": (None, compute), "cpp": (cpp, compute)}
    if previous is not None:
        runs["previous_scipy"] = (None, previous)
    # Warm both public routes. A silent fallback would invalidate this comparison.
    with patch.object(backend, "native", None):
        reference = compute()
    with (patch.object(backend, "native", cpp),
          patch.object(cpp, "resample_affine", wraps=cpp.resample_affine) as kernel):
        result = compute()
        kernel.assert_called()
    if (result.kind != reference.kind or result.data.dtype != reference.data.dtype
            or result.shape != reference.shape or not result.spatial.same(reference.spatial)):
        raise ValueError("resampled volume metadata differs between backends")
    if reference.kind == "label":
        np.testing.assert_array_equal(result.data, reference.data)
        ids = np.unique(result.data)
        np.testing.assert_array_equal(ids, LABEL_IDS)
        checks = dict(exact_labels=True, ids=[str(int(v)) for v in ids])
    else:
        np.testing.assert_allclose(result.data, reference.data, rtol=1e-12, atol=1e-10)
        checks = dict(max_abs_error=float(np.max(np.abs(result.data-reference.data))))
        if previous is not None:
            np.testing.assert_allclose(previous().data, reference.data, rtol=1e-12, atol=1e-10)
    shape = result.shape
    del reference, result

    # Measure traced allocations on separate calls. This excludes untracked
    # native allocations and does not measure the process resident set.
    peak = {}
    times = {key: [] for key in runs}
    for key, (impl, fn) in runs.items():
        with patch.object(backend, "native", impl):
            tracemalloc.start()
            try:
                fn()
                peak[key] = tracemalloc.get_traced_memory()[1] / 2**20
            finally:
                tracemalloc.stop()
    for i in range(5):
        for key in (reversed(runs) if i % 2 else runs):
            impl, fn = runs[key]
            with patch.object(backend, "native", impl):
                start = perf_counter()
                fn()
                times[key].append(1000*(perf_counter()-start))
    ms = {key: median(values) for key, values in times.items()}
    return dict(output_shape_xyz=shape, median_ms=ms, samples_ms=times, traced_peak_mib=peak,
                speedup=ms["python"]/ms["cpp"], **checks)


def benchmark():
    cpp = backend._load("cpp")
    image, labels, _ = phantom()
    image = image.with_data(np.asfortranarray(image.data, np.int16))
    labels = labels.with_data(np.asfortranarray(LABEL_IDS[labels.data]))
    spacing = [.4]*3
    transform = np.eye(4)
    transform[:3, :3] = mpr.rotation_basis([13, -7, 9])
    transform[:3, 3] = [1.2, -.7, .6]
    report = dict(platform=platform.platform(), python=platform.python_version(), api=cpp.api_version,
                  numpy=np.__version__, scipy=scipy.__version__, shape_xyz=image.shape,
                  spacing_mm=image.spatial.spacing.tolist(), isotropic_mm=spacing,
                  fixed_to_moving_lps=transform.tolist(), input_order="F")
    for volume in (image, labels):
        previous = (lambda: _previous_linear(image, spacing)) if volume.kind == "intensity" else None
        report["isotropic_"+volume.kind] = compare(
            cpp, lambda: preprocessing.resample(volume, spacing), previous)
        report["rigid_"+volume.kind] = compare(
            cpp, lambda: registration.resample_affine(volume, image, transform))
    return report


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
