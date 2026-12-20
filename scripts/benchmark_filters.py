"""Compare public 3D image operations on the same anisotropic synthetic crossing."""
import json
import platform
from statistics import median
from time import perf_counter
import tracemalloc
from unittest.mock import patch

import numpy as np
import scipy

from eonmedimage import backend, morphology, preprocessing, segmentation
from examples.slab_demo import phantom


def compare(cpp, operation, source, *args):
    # Warm both routes through the public API and verify dispatch before
    # timing. A reference fallback must not count as a native measurement.
    name = operation.__name__
    with patch.object(cpp, name, wraps=getattr(cpp, name)) as kernel:
        with patch.object(backend, "native", None):
            reference = operation(source, *args)
        kernel.assert_not_called()
        with patch.object(backend, "native", cpp):
            actual = operation(source, *args)
        kernel.assert_called()
    del kernel
    for volume in (reference, actual):
        if (volume.shape != source.shape or not volume.spatial.same(source.spatial)
                or volume.kind != reference.kind or volume.data.dtype != reference.data.dtype):
            raise ValueError(f"{name} output metadata mismatch")
    if reference.kind == "mask":
        np.testing.assert_array_equal(actual.data, reference.data)
        checks = dict(exact_mask=True, foreground_voxels=int(np.count_nonzero(reference.data)))
    else:
        np.testing.assert_allclose(actual.data, reference.data, rtol=1e-12, atol=1e-11)
        checks = dict(max_abs_error=float(np.max(np.abs(actual.data-reference.data))))
    del reference, actual

    # Separate traced allocations from timing. Native scratch outside Python's
    # allocator is excluded, so these peaks do not measure process RSS.
    engines = {"python": None, "cpp": cpp}
    peak = {}
    times = {key: [] for key in engines}
    for key, impl in engines.items():
        with patch.object(backend, "native", impl):
            tracemalloc.start()
            try:
                operation(source, *args)
                peak[key] = tracemalloc.get_traced_memory()[1] / 2**20
            finally:
                tracemalloc.stop()
    for i in range(5):
        for key in (reversed(engines) if i % 2 else engines):
            with patch.object(backend, "native", engines[key]):
                start = perf_counter()
                operation(source, *args)
                times[key].append(1000*(perf_counter()-start))
    ms = {key: median(samples) for key, samples in times.items()}
    return dict(median_ms=ms, samples_ms=times, traced_peak_mib=peak,
                speedup=ms["python"]/ms["cpp"], **checks)


def benchmark():
    cpp = backend._load("cpp")
    image, _, _ = phantom()
    sigma = .8
    seeds, low, high = [[0., 0., 4.]], 140, 600
    # Reuse one segmentation for every mask operation. The region grow is
    # timed independently, outside both closing and distance measurements.
    with patch.object(backend, "native", None):
        mask = segmentation.region_grow(image, seeds, low, high)
    report = dict(platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, api=cpp.api_version,
                  shape_xyz=image.shape, spacing_mm=image.spatial.spacing.tolist(),
                  intensity_dtype=str(image.data.dtype), sigma_mm=sigma,
                  seeds_lps_mm=seeds, low=low, high=high)
    report["gaussian"] = compare(cpp, preprocessing.gaussian, image, sigma)
    report["region_grow"] = compare(cpp, segmentation.region_grow, image, seeds, low, high)
    for radius in (.8, 2.):
        report[f"close_{radius}mm"] = compare(cpp, morphology.binary_morphology, mask, "close", radius)
    for mode in ("inside", "signed"):
        report[f"distance_{mode}"] = compare(cpp, morphology.distance_transform, mask, mode)
    return report


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
