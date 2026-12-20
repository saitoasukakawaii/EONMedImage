"""Compare complete enhancement and seeded mask generation on the same CPU."""
import json
import platform
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import scipy

from eonmedimage import backend, vessel_enhancement as ve
from examples.slab_demo import phantom


def benchmark():
    image, _, _ = phantom()
    settings = dict(sigmas_mm=[.8, 1.2, 2.], polarity="bright", gamma=40.)
    selection = dict(low=.08, high=.30, seeds_lps_mm=[[0., 0., 4.]])
    engines = {"python": None, "cpp": backend._load("cpp")}
    times = {key: [] for key in engines}

    def run(key):
        with patch.object(ve, "native", engines[key]):
            started = perf_counter()
            maps = ve.enhance(image, **settings)
            mask = ve.candidate_mask(maps, **selection)
            elapsed = 1000*(perf_counter()-started)
        return elapsed, maps.response.data, maps.scale_mm.data, mask.data

    # Warm up both paths before timing. Alternate order to limit thermal bias.
    _, response, scale, mask = run("python")
    _, actual, scales, candidate = run("cpp")
    np.testing.assert_allclose(actual, response, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(scales, scale)
    np.testing.assert_array_equal(candidate, mask)
    for i in range(5):
        for key in (reversed(engines) if i % 2 else engines):
            times[key].append(run(key)[0])
    medians = {key: median(samples) for key, samples in times.items()}
    return dict(platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, api=engines["cpp"].api_version,
                shape_xyz=image.shape, spacing_mm=image.spatial.spacing.tolist(),
                settings=settings, selection=selection, samples_ms=times, median_ms=medians,
                speedup=medians["python"]/medians["cpp"],
                max_response_error=float(np.max(np.abs(response-actual))),
                exact_scale_and_mask=True, candidate_voxels=int(mask.sum()))


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
