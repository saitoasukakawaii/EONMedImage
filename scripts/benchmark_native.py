"""Local same-input comparisons. Run as python -m scripts.benchmark_native."""
import json
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import _eonmed_native as cpp

from eonmedimage import ImageVolume, mpr, slab, label_editor
from eonmedimage.vascular import track_quality
from eonmedimage.vascular.section_explorer import Explorer
from eonmedimage.vascular.section_track import SectionTrack
from scripts.section_demo import generate


def compare(module, fn, check):
    times = {}
    results = []
    for name, impl in (("python",None),("cpp",cpp)):
        with patch.object(module,"native",impl):
            results.append(fn())
            samples = []
            for _ in range(5):
                start = perf_counter()
                fn()
                samples.append(1000*(perf_counter()-start))
            times[name] = median(samples)
    check(*results)
    return dict(median_ms=times,speedup=times["python"]/times["cpp"])


def equal(a,b):
    if a!=b:
        raise ValueError("Different contact reports")


def main():
    report = dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__)
    image = ImageVolume(np.random.default_rng(27).normal(size=(128,128,128)).astype(np.float32))
    report["mpr_3x257x257"] = compare(slab, lambda:mpr.reformat(
        image,[63,63,63],half_width_mm=64,pixel_step_mm=.5,basis_lps=mpr.rotation_basis([10,5,35])
        )["intensity"],lambda x,y:np.testing.assert_allclose(x,y,atol=1e-12,rtol=1e-12))
    labels = image.with_data(np.zeros(image.shape,np.uint8),"label")
    def brush():
        session = label_editor.LabelSession(labels,[0,1],max_edits=500000)
        session.brush([64,64,64],40,0,1)
        return session.volume().data
    report["brush_40mm"] = compare(label_editor,brush,np.testing.assert_array_equal)
    with TemporaryDirectory() as folder:
        root = Path(folder)/"demo"
        generate(root)
        view = Explorer(root/"spec.json")
        for last in (10,25,50):
            a,b = [SectionTrack(view,name,0,last) for name in ("true_lumen","false_lumen")]
            report[f"paired_audit_{len(a.mesh.faces)}_faces_each"] = compare(
                track_quality,lambda:track_quality.audit(a,b),equal)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
