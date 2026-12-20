# MEDIMG-IMAGING-12 · Multiscale vessel enhancement

This local research workflow highlights bright or dark tubular features
directly on the source grid. It preserves the original shape, orientation,
spacing and LPS origin. No isotropic resampling or trained model is required.

![Bright and dark tubes on a synthetic anisotropic grid, with response and selected scales](vessel-enhancement.png)

## Try it on two crossing tubes

From a checkout, generate a synthetic volume, its reference labels, two
specifications and two output directories. Use a new directory for each run.
Add `--plot` with Matplotlib installed to reproduce the comparison above.

```sh
python -m pip install ".[gui,medical]"
python examples/vessel_enhancement_demo.py output/vessel-demo
eonmedimage gui
```

1. Open **Vessel enhancement**, enter the path to
   `output/vessel-demo/tubes.npz` and review the input. Leave the ROI blank.
   The reference `labels.npz` is used only to evaluate the example.
2. Choose **bright**, enter scales `0.8 1.2 2.0` mm and gamma `40`, then
   select **Enhance vessels**. At source Z slice 20, inspect X = Y = 80.
   The yellow crosshair marks the same voxel in all four panels.
3. Set the low and strong thresholds to 0.08 and 0.30. Click **Use inspected
   voxel as the only seed** to select the connected structure at LPS
   (0, 0, 4) mm. Cyan shows the candidate. Adjusting thresholds or seeds
   reuses the computed response. Changing the image, ROI, scales, gamma
   or polarity requires a new enhancement.
4. Choose an export format and a new local directory. Use **Save candidate
   and maps**. In [Linked MPR viewer](MEDIMG_IMAGING_11_SLAB.md), load the
   original intensity image and `candidate.npz` as the overlay, then highlight
   label 1. The [local segmentation editor](MEDIMG_IMAGING_06_EDITOR.md)
   accepts this label file on grids of up to eight million voxels.
5. Repeat with **dark**, slice 10 and LPS (0, 0, −4) mm. Compare the
   original intensity and the response at the two different depths.

On this fixed synthetic example the center ray has a bright response peak
at +4 mm and a dark response peak at −4 mm. The original bright intensity
peaks at +4.8 mm. Enhancement measures local shape, so its peak can differ
from an intensity extremum. The example prints the Dice overlap against
the corresponding reference label. These values apply only to this phantom.

## Reproduce a result from the command line

```sh
eonmedimage vessel-enhance output/vessel-demo/bright.json output/vessel-demo/repeat
```

An example specification with optional NIfTI copies follows. File paths are
relative to the specification. For a binary region of interest, add
`"roi": "region.npz"` on exactly the same grid.

```json
{
  "image": "tubes.npz",
  "coordinate_system": "LPS",
  "units": "mm",
  "sigmas_mm": [0.8, 1.2, 2.0],
  "polarity": "bright",
  "gamma": 40.0,
  "low": 0.08,
  "high": 0.30,
  "seeds_lps_mm": [[0, 0, 4]],
  "extra_format": "nifti",
  "reviewed": true
}
```

| File | Contents |
| --- | --- |
| `response.npz` | Maximum tubular response across scales, float32 in [0, 1] |
| `scale_mm.npz` | Winning Gaussian sigma in mm, zero where the response is zero |
| `candidate.npz` | Binary uint8 mask, ready for independent review |
| `report.json` | Parameters, source and ROI fingerprints, spatial metadata, candidate voxel count, volume in mm³ and output fingerprints |

Omit `extra_format` for NPZ only. Choose `nifti`, `nrrd` or `mha` for three
additional scalar files with SimpleITK. Each additional file is read back
before publication. Voxel values and types must match, handedness must be
preserved, and the largest corner or basis displacement must be at most
0.001 mm. The report includes the measured errors. Existing output
directories are refused.

On Windows, ITK drivers may misread non-ASCII paths. The volume reader and
writer use an ASCII relative path where possible. Otherwise they stage a
single file in a temporary directory and remove it after use. Configure a
controlled local ASCII-only temporary directory for sensitive images.

## Python and parameter choices

```python
from eonmedimage.io.volume import read_volume
from eonmedimage.vessel_enhancement import enhance, candidate_mask

image = read_volume("output/vessel-demo/tubes.npz")
maps = enhance(image, sigmas_mm=[.8, 1.2, 2.], polarity="bright", gamma=40.)
mask = candidate_mask(maps, low=.08, high=.30, seeds_lps_mm=[[0, 0, 4]])
```

- Choose 1–8 distinct positive sigma values in mm. Each must span 0.5–16
  voxels along **every** axis. The smallest winning sigma breaks a tie.
  Sigma describes a filter width. It cannot be read as a vessel diameter.
- Gamma is a positive contrast scale in source intensity units. Increasing
  it suppresses weak curvature. The demo values are specific to the synthetic
  source. Responses do not express probabilities.
- Set `0 < low <= high <= 1`. Six-connected components at or above the low
  threshold survive if they include a high-threshold voxel. With seeds,
  only components containing at least one seed survive. Every seed must
  connect to a strong voxel. Half-voxel ties use the higher index as in MPR.
- An optional aligned binary ROI limits results and connectivity. The
  convolution uses surrounding source intensities across the ROI boundary
  to avoid artificial edges. Outside the ROI both maps are zero.

## Implementation and limits

At each scale the filter evaluates a scale-normalized 3D Hessian with
separable, moment-corrected Gaussian derivatives. Each axis uses its own
sigma in voxels. Kernels extend four sigma to each side, rounded up, and
reflect at the image boundary. Overlapping input blocks supply full filter
support at internal boundaries. Hessian eigenvalues are ordered by absolute
magnitude. Bright tubes require both larger-magnitude eigenvalues to be
negative, dark tubes positive. The Frangi shape factors use α = β = 0.5.
The default backend uses NumPy/SciPy. With the [API 7 native extension](MEDIMG_CPP.md#vessel-enhancement)
the separable derivatives, tubular response and six-connected candidate
extraction run in C++20. Both paths share block scheduling, scale selection,
ROI handling and conversion of LPS seeds to voxel indices. Traversal spans
the full response grid, including connections across filtering block faces.
Opposite, equal-magnitude curvatures that make the transverse sign ambiguous
give zero response on both paths.
The earlier isotropic `preprocessing.vesselness` API is unchanged.

Inputs must have at least three voxels per axis. The limits are 128 million
source voxels, 256 million active block voxels summed over scales, and
1.5 billion padded block voxels. The two output maps, source and candidate
still require memory for the full grid. Crop large inputs before processing.
The response may miss branches, show unrelated tubular structures or change
near image boundaries. Check the original data and review any proposed mask.
Automated tests cover synthetic geometry, file round trips and workbench
interactions. There is no clinical validation.
