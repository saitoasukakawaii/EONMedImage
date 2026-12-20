# MEDIMG-IMAGING-11 · Thick-slab image review

The circled pixel lies between two synthetic tubes. The center plane shows
background. A maximum projection selects the bright branch above it and a
minimum projection selects the dark tube below it. Their projected overlap
alone cannot establish a connection between the tubes.

![Four reformats and the sampled depth profile through the same crossing](slab-projections.png)

## Try the crossing

From a checkout, install the viewer and generate a fresh example directory.
The script uses synthetic arrays only. Add `--plot` with Matplotlib installed
to regenerate the figure.

```sh
python -m pip install ".[gui]"
python examples/slab_demo.py output/slab-demo
eonmedimage gui
```

1. Open **Linked MPR viewer**. Select `output/slab-demo/tubes.npz` as the
   intensity volume and `output/slab-demo/labels.npz` as the label volume.
   Review the local files and confirm. Leave the center and rotation blank.
2. Set half width to 30 mm, pixel step to 0.25 mm, window minimum to −320
   and maximum to 400. Choose **Maximum (MIP)**, a 16 mm slab and a maximum
   depth step of 0.4 mm. Inspect the axial view at row 120, column 120.
3. Switch projection modes to compare the same ray. In either extremum mode,
   use **Open peak in linked single slices** to center all three views on
   the selected sample. Clear the shared center to return to the crossing.
4. For a curved strip, open **CPR preview** on `output/slab-demo/cpr.npz`.
   Compare angles and inspect a station and offset. The curved example uses
   a narrower 6 mm slab following the bright trunk.

| Mode | Center pixel intensity | Sample depth | Label source |
| --- | ---: | ---: | --- |
| Single | 45 | 0 mm | 0, background |
| MIP | 370 | +4.8 mm | 1, bright branch |
| MinIP | −300 | −4.0 mm | 2, dark tube |
| Mean | 55.11 | 41 valid samples | 0, center plane |

The numbers are synthetic intensity units. A selected depth locates an
interpolated sample. It need not coincide with a voxel center or vessel axis.

## Reproduce a projection

The generator saves the input volumes, centerline, JSON specifications and
derived NPZ files. Both commands require a new output filename.

```sh
eonmedimage mpr output/slab-demo/mip.json output/slab-demo/repeat-mip.npz
eonmedimage cpr output/slab-demo/cpr.json output/slab-demo/repeat-cpr.npz
```

The same three options apply to [MPR](MEDIMG_IMAGING_03_MPR.md) and
[CPR](MEDIMG_IMAGING_02_CPR.md) JSON and Python calls. Select `"mip"`,
`"minip"` or `"mean"` and supply positive `slab_thickness_mm` and
`slab_step_mm`. Omit all three for the single-plane v1 format.

```python
from eonmedimage import mpr
from eonmedimage.io.volume import read_volume

image = read_volume("output/slab-demo/tubes.npz")
labels = read_volume("output/slab-demo/labels.npz", "label")
views = mpr.reformat(image, [0, 0, 0], half_width_mm=30, pixel_step_mm=.25,
                     overlay=labels, projection="mip",
                     slab_thickness_mm=16, slab_step_mm=.4)
print(mpr.pixel_info(views, 0, 120, 120))
values = mpr.depth_profile(image, views, 0, 120, 120)
depths = views["depth_offsets_mm"]
```

Use the same source volume when sampling a profile. MPR depth follows the
third column of each `pixel_to_lps` matrix. For CPR at angle θ the offset
direction is `cos(θ) u + sin(θ) v` and positive depth follows
`−sin(θ) u + cos(θ) v` at each station. CPR station spacing can vary. As with
single-plane CPR, neighboring rays may overlap near a bend.

## Sampling and archive fields

The slab spans half the thickness on each side. Each half uses
`ceil(half_thickness / requested_step)` equal intervals. Both faces and zero
depth are sampled. The CLI reports actual spacing, which can be smaller than
requested. Each ray is limited to 513 samples, with up to 64 million samples
across all views. The [native backend](MEDIMG_CPP.md#planar-and-curved-projections)
reduces each ray in C++ and returns intensity, coverage and peak location.
The inspector still requests a complete depth profile. The standalone C ABI is unchanged.

Projected NPZ files use schema version 2 and retain the original center-plane
mapping. Their additional arrays are listed below.

| Field | Meaning |
| --- | --- |
| `projection` | Scalar mode string |
| `depth_offsets_mm` | Increasing signed depths shared by all rays |
| `valid_count` | Number of in-bounds samples per pixel |
| `center_valid` | Whether depth zero is in bounds |
| `peak_offset_mm` | Selected signed MIP or MinIP depth, NaN on empty rays, omitted for mean |

Only samples in the closed voxel-center box contribute. Empty rays have
false `valid`, NaN intensity and a zero overlay placeholder. Mean uses the
arithmetic mean of available samples and a center-plane label only where
`center_valid` is true. MIP and MinIP use the nearest integer label at the
selected sample. Numerically tied extrema prefer the closest depth to zero,
then the negative side. A float64 roundoff tolerance accounts for cancellation
in signed images. For ambiguous peaks the sampler checks the local weighted
absolute intensities, preventing distant outliers from erasing distinct peaks.
The inspector reports the center point as `lps_mm` and the
selected sample as `peak_lps_mm`, which is null for mean or empty rays.

This workflow is for research visualization. Coarse sampling can miss narrow
features. Review partial coverage and inspect the original slices before
interpreting a projection. Keep local images and derived files in controlled
storage. The example and automated tests use synthetic data.
