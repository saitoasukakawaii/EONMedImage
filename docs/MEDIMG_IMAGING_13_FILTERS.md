# 3D filtering and seeded segmentation

This example isolates a bright tube on a synthetic grid and measures
voxel-center distances in millimetres. The thresholds and seed apply only
to the supplied phantom. Inspect the result on the source image before
using a mask in a downstream workflow.

## Run on a synthetic volume

From the repository root, install the package and the optional native
extension with `python -m pip install . ./native`. For C++ select
`EONMEDIMAGE_BACKEND=cpp` before launch. On PowerShell use
`$env:EONMEDIMAGE_BACKEND = "cpp"`. The default Python backend can run
the same commands with only the main package installed.

Start with a new output directory. The demo creates it and writes a synthetic
intensity volume, labels and independent projection examples.

```sh
python examples/slab_demo.py output/filters-demo
eonmedimage gaussian output/filters-demo/tubes.npz output/filters-demo/smooth.npz --sigma-mm 0.8
eonmedimage segment output/filters-demo/smooth.npz output/filters-demo/grown.npz --low 140 --high 600 --seed 0 0 4
eonmedimage morphology output/filters-demo/grown.npz output/filters-demo/closed.npz --operation close --radius-mm 0.8
eonmedimage distance output/filters-demo/closed.npz output/filters-demo/signed.npz --mode signed
eonmedimage inspect output/filters-demo/signed.npz
```

The 161 × 161 × 31 input has spacing (0.4, 0.4, 0.8) mm. The example
retains 10,861 voxels after seeded growth and 10,603 after closing. A
closing can remove voxels where a tube reaches an image face because the
intermediate dilation is clipped to the grid. The signed field spans
approximately −36.02 to +3.22 mm. Check that `signed > 0` recovers the
closed mask exactly.

NPZ works with the base installation. Install `eonmedimage[medical]` to use
scalar 3D NIfTI, NRRD and MHA files. The commands preserve the spatial
grid. Use fresh output paths for each stage. The new `gaussian`,
`morphology` and `distance` commands reject existing destinations.

## Python workflow

```python
import numpy as np
from eonmedimage.io.volume import read_volume
from eonmedimage.preprocessing import gaussian
from eonmedimage.segmentation import region_grow
from eonmedimage.morphology import binary_morphology, distance_transform

image = read_volume("output/filters-demo/tubes.npz")
smooth = gaussian(image, sigma_mm=0.8)
grown = region_grow(smooth, seeds_lps=[[0, 0, 4]], low=140, high=600)
closed = binary_morphology(grown, "close", radius_mm=0.8)
field = distance_transform(closed, mode="signed")
assert field.spatial.same(image.spatial)
np.testing.assert_array_equal(field.data > 0, closed.data)
```

## Parameters and boundaries

- **Gaussian.** The scalar standard deviation is in mm. Each axis uses
  sigma divided by its spacing with a radius rounded to the nearest voxel
  at four sigma. Edges reflect across the outer half-voxel. Zero gives a
  float64 copy. Sigma must be finite and nonnegative and cannot exceed
  16,384 voxels on any axis.
- **Region growing.** The interval includes both endpoints. Use decimal
  integer arguments for exact 64-bit integer bounds. Repeat `--seed X Y Z`
  to take the union of six-connected components containing those seeds.
  Without a seed, `segment` thresholds every voxel. Every seed must lie
  within the image and qualify for the interval. Coordinates are patient
  LPS mm. Halfway positions now choose the larger voxel index, including
  callers of `seed_index` in path editing. Earlier versions rounded ties
  to even. Check saved seeds at exact half voxels when replaying a case.
- **Morphology.** Supply a binary mask and a nonnegative finite radius in
  mm. A voxel belongs to the ball if its center is within or on the
  requested radius. Dilation expands foreground and erosion shrinks it.
  Opening erodes then dilates. Closing dilates then erodes. Every pass uses
  zero exterior. A radius below the smallest spacing leaves the mask
  unchanged. At three times that spacing and above the implementation uses
  distance transforms to avoid building a large footprint.
- **Distance.** `inside` gives distance to background on foreground voxels
  and zero elsewhere. The first layer beyond each face counts as background.
  `outside` gives distance to foreground on background voxels and zero
  elsewhere. `signed` is inside minus outside. An empty mask gives an all-zero
  inside field and is rejected for outside and signed fields. Values refer
  to voxel centers, with no half-voxel surface correction.

The [C++20 example and benchmark](MEDIMG_CPP.md#3d-filters-and-segmentation)
show the buffer layout, units at the native boundary and independent timings
for each operation. Synthetic agreement alone cannot establish clinical
accuracy.
