"""Measure thick MPR and seeded mask updates on a synthetic crossing."""
import json
import platform
from statistics import median
from time import perf_counter
import tracemalloc
from unittest.mock import patch

import numpy as np
import scipy

from eonmedimage import backend, mpr, slab, vessel_enhancement as ve
from examples.slab_demo import phantom


def compare(module, cpp, compute):
    engines = {"python": None, "cpp": cpp}
    times = {k: [] for k in engines}
    peak = {}
    # Warm up, check provenance and coverage, then trace allocations in a
    # separate call. tracemalloc does not measure the native stack or RSS.
    with patch.object(module, "native", None):
        expected = compute()
    with patch.object(module, "native", cpp):
        actual = compute()
    if expected.keys() != actual.keys():
        raise ValueError("backend output fields differ")
    for name, ref in expected.items():
        if name == "intensity":
            np.testing.assert_allclose(actual[name], ref, rtol=1e-12, atol=1e-11, equal_nan=True)
        else:
            np.testing.assert_array_equal(actual[name], ref)
    for key, impl in engines.items():
        with patch.object(module, "native", impl):
            tracemalloc.start()
            try:
                compute()
                peak[key] = tracemalloc.get_traced_memory()[1] / 2**20
            finally:
                tracemalloc.stop()
    for i in range(5):
        for key in (reversed(engines) if i % 2 else engines):
            with patch.object(module, "native", engines[key]):
                start = perf_counter()
                compute()
                times[key].append(1000*(perf_counter()-start))
    ms = {k: median(v) for k, v in times.items()}
    return dict(median_ms=ms, samples_ms=times, traced_peak_mib=peak,
                speedup=ms["python"]/ms["cpp"], fields_checked=sorted(expected))


def benchmark():
    cpp = backend._load("cpp")
    image, labels, _ = phantom()
    options = dict(mode="plane", center_lps_mm=[0, 0, 0], half_width_mm=30, pixel_step_mm=.25,
                   slab_thickness_mm=16, slab_step_mm=.4)
    report = dict(platform=platform.platform(), python=platform.python_version(), api=cpp.api_version,
                  numpy=np.__version__, scipy=scipy.__version__, shape_xyz=image.shape,
                  spacing_mm=image.spatial.spacing.tolist(), options=options)
    for mode in ("mip", "minip", "mean"):
        report[mode] = compare(slab, cpp, lambda: mpr.reformat(
            image, overlay=labels, projection=mode, **options))
    # Isolate interactive threshold and seed changes from filter construction.
    with patch.object(ve, "native", cpp):
        maps = ve.enhance(image, sigmas_mm=[.8, 1.2, 2.], polarity="bright", gamma=40.)
    selection = dict(low=.08, high=.30, seeds_lps_mm=[[0., 0., 4.]])
    report["selection"] = selection
    report["mask"] = compare(ve, cpp, lambda: {"mask": ve.candidate_mask(maps, **selection).data})
    return report


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
