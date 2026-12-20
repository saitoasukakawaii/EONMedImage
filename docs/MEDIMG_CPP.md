# MEDIMG-CPP-01–45 · incremental native migration

The Python package remains independently installable. The native wheel replaces selected kernels in existing workflows. The standalone SDK also builds without Python or VTK. Both use C++20.

## Run from a checkout

Use Python 3.10 or newer and a C++20 toolchain. The following shell commands run the same suite twice.

```sh
python -m pip install '.[test]' ./native
EONMEDIMAGE_BACKEND=python python -m pytest -q
EONMEDIMAGE_BACKEND=cpp python -m pytest -q
EONMEDIMAGE_BACKEND=cpp python -c "from eonmedimage.backend import name; print(name)"
python -m scripts.benchmark_native
```

In PowerShell set `$env:EONMEDIMAGE_BACKEND = "cpp"` before starting Python or the GUI. Set it to `python` and restart to return to the reference path. The default is `python`. Explicit `cpp` fails if the module is missing. Optional `auto` falls back only for an absent extension. Incompatible API versions, runtime errors and missing dependencies of an installed module surface to the caller. Rebuild the extension after native changes. There is no binary release in this change.

See [vascular examples and verification](MEDIMG_CPP_VASCULAR.md) for CPP-13–16. The extension requires API 7 (native package 0.7.0). Upgrade with `python -m pip install --upgrade ./native`. Earlier extensions lack one or more imaging kernels and are rejected in both `cpp` and `auto` modes. The standalone C ABI is still version 1.

See [surface operations and optional ITK/VTK bridges](MEDIMG_CPP_SURFACES.md) for CPP-17–24.

### C and C++ consumers

```sh
cmake -S native -B build-sdk -DCMAKE_BUILD_TYPE=Release
cmake --build build-sdk --config Release
ctest --test-dir build-sdk -C Release --output-on-failure
cmake --install build-sdk --config Release --prefix "$PWD/installed-sdk"
cmake -S native/examples -B consumer -DCMAKE_PREFIX_PATH="$PWD/installed-sdk"
cmake --build consumer --config Release
ctest --test-dir consumer -C Release --output-on-failure
```

Use `find_package(EONMedImage CONFIG REQUIRED)` and link `EONMed::eonmed_core` for the header API or `EONMed::eonmed` for the shared library. See [the installed consumer](../native/examples/consumer.cpp) and [C declarations](../native/include/eonmed/sdk.h).

C ABI version 1 exposes a batch sampler, a [single-plane MPR sampler](MEDIMG_CPP_HOSTS.md) and indexed surface area. Pass aligned, disjoint, caller-owned buffers with element counts. XYZ volumes are contiguous with z fastest. The batch sampler uses a 3×4 row-major affine to map LPS millimetres to continuous voxel indices. It rejects out-of-domain batches without writing partial results. The plane sampler uses a separate origin and 3×3 inverse, returning a validity mask and NaN padding. Mesh indices are signed 64-bit, zero-based triples. No exceptions or allocations cross the C boundary. The native library does not own Python arrays. Keep borrowed buffers stable throughout calls, including while the GIL is released.

## Migration ledger

Each row defines the scope for this increment. Integration means a kernel is called from the existing workflow. Remaining work is listed explicitly.

| CPP | Current delivery | Remaining scope |
|---|---|---|
| 01 | CMake targets for core, SDK and extension | Distribution presets |
| 02 | C++20 typed borrowed volume, checked dimensions | Strided host views |
| 03 | Optional pybind11 wheel and API version check | Published wheels |
| 04 | Python, cpp and auto dispatch with reference tests | Additional adapters |
| 05 | LPS inverse affine in native sampler | Spatial metadata stays in Python |
| 06 | Trilinear interpolation and boundary checks | More zero-copy scalar types |
| 07 | Fused MPR scan lines | Overlay nearest labels stay in NumPy |
| 08 | Fused CPR scan lines | Frame construction stays in Python |
| 09 | Sphere and swept physical brush | Session state, label IDs and undo remain in Python |
| 10 | Median-split bounding volume hierarchy | Persistent mesh cache |
| 11 | Batched stroke candidate queries | Single-click picking and final barycentric hit remain in Python |
| 12 | BVH pair search and triangle separating axes | Shared-edge handling and report assembly remain in Python |
| 13 | Physical clearance, six-neighbour multi-target routes, skeleton graph and arc length | Lee thinning, endpoint filtering and tree reports remain in Python |
| 14 | Intensity reslices and nearest anatomical label profile samples | Frame transforms and measurement reports remain in Python |
| 15 | Binary lumen and tear boundary tracing plus cyclic ring correspondence | General scalar isocontours and polygon simplification remain in scikit-image |
| 16 | Physical arc interpolation of anchor displacements and propagated track connectivity | Validation and edit history remain in Python |
| 17 | Native binary marching-cubes traversal and shared vertex assembly | Reference stencils and duplicate-face retry use scikit-image |
| 18 | Taubin wall smoothing with fixed boundaries and circular Laplacian | Edit history and quality gates remain in Python |
| 19 | Shared-edge half-space clipping integrated with branch cuts | Port placement and crossing checks remain in Python |
| 20 | Outward oriented cap triangulation with collinear rim vertices | Polygon validation and cap selection remain in Python |
| 21 | Installed ITK image bridge with XYZ conversion and LPS geometry | Buffered scalar 3D images only |
| 22 | Direct VTK tagged polydata bridge | Triangles only |
| 23 | Native ITK MHA, NRRD and NIfTI scalar reader and writer | DICOM and Python IO stay on existing readers |
| 24 | Versioned LPS/mm VTP with cross-language replay | Generic untagged files use existing importers |
| 25 | ABI 1 with atomic batch, area and oblique MPR calls | Additional operations |
| 26 | Caller-owned intensity, validity and uint64 overlay buffers with .NET 10 example | EONStudio UI integration pending |
| 27 | Indexed area API and reviewed open-wall [EONMesh bundle](MEDIMG_BRANCH_HANDOFF.md) | In-process EONMesh linkage pending |
| 28 | Installed C/C++ and .NET tests, Python MPR parity and EONMesh branch build | Broader platform and geometry coverage |
| 29 | Same-input benchmark with result checks | Larger representative datasets |
| 30 | Linux and Windows CI definitions | macOS qualification |
| 31 | Native source wheel build and SDK install | Signed platform artifacts |
| 32 | Opt-in deployment and rollback instructions | Production release and acceptance pending |
| 33 | Separable physical Hessian on padded XYZ blocks with per-axis moment correction | Full-volume planning stays in Python |
| 34 | Symmetric 3 × 3 eigenvalues, polarity filtering and Frangi response in C++20 | Block scheduling and edit history stay in Python |
| 35 | C++ header consumer, API 6 binding, block parity and timed synthetic comparison | Independent clinical validation and other CPU targets |
| 36 | One typed ray sampler for single slices, curved strips and depth profiles | Overlay IDs and geometry metadata stay in Python |
| 37 | Native MIP, MinIP and mean with coverage, signed peak depth and local tie checks | No new C ABI entry points |
| 38 | Global six-neighbor hysteresis with optional voxel seeds and constant auxiliary traversal space | Full response volume and mask must fit in memory |
| 39 | Shared destination-to-source grid for preprocessing and affine registration | Transform estimation stays in SimpleITK |
| 40 | Typed 3D nearest and trilinear resampling with an axis lookup table for aligned volumes | Cubic interpolation stays in SciPy |
| 41 | Exact 64-bit labels, reflected grids, singleton axes and installed SDK tests | Resampling has no C ABI entry point |
| 42 | Separable 3D Gaussian convolution with reflected edges and double output | The host converts mm to per-axis voxel sigma |
| 43 | Typed, multi-seed region growing and shared traversal with vessel hysteresis | Six-connected, inclusive interval |
| 44 | Physical ball dilation, erosion, opening and closing | Binary masks with zero exterior |
| 45 | Separable Euclidean distance transform shared with vascular processing | Distances between voxel centers |

## 3D filters and segmentation

The [CLI and Python walkthrough](MEDIMG_IMAGING_13_FILTERS.md) runs all four
operations on a synthetic volume. A C++20 host can use these headers directly.
Pass contiguous XYZ arrays with Z varying fastest, separate output buffers
and binary masks encoded as bytes with values 0 and 1. Keep the input alive
throughout each call and discard the output if an exception occurs.

```cpp
#include <eonmed/gaussian.hpp>
#include <eonmed/region_grow.hpp>
#include <eonmed/morphology.hpp>
#include <array>
#include <cmath>
#include <cstdint>

int main() {
    using namespace eonmed;
    const Shape size{9,9,3};
    const Vec spacing{.5,.5,2.};
    std::array<double,243> tube{}, filtered{}, field{};
    std::array<std::uint8_t,243> mask{}, expanded{};
    const Shape seeds[] = {{4,4,1}};
    for (int z=0; z<3; ++z) tube[(4*9+4)*3+z] = 1.;
    // Physical sigma 0.25 mm divided by each axis spacing.
    gaussian<double>(tube, size, {.5,.5,.125}, filtered);
    region_grow<double>(filtered, size, seeds, .5, 1., mask);
    binary_morphology(mask, size, spacing, Morphology::dilate, .5, expanded);
    distance_map(expanded, size, spacing, DistanceMode::signed_distance, field);
    return std::abs(field[(4*9+4)*3+1] - std::sqrt(.5)) < 1e-12 && field[0] < 0 ? 0 : 1;
}
```

The host converts LPS seed positions to XYZ indices and divides physical
sigma by spacing before calling the filter. Morphology and distance maps
take XYZ spacing directly in millimetres. Here the center is one in-plane
diagonal from background, including after expansion along both in-plane axes.
The signed field uses voxel centers and the sign is positive inside.

### Synthetic 3D filter benchmark

Run `python -m scripts.benchmark_filters` with API 7 installed. The script
checks geometry, dtype, exact mask equality and floating-point agreement
before timing five alternating calls per backend. The table shows median
wall time on Windows x64 with Python 3.13.15, NumPy 2.5.5 and SciPy 1.18.1.
The 161 × 161 × 31 int16 phantom has spacing (0.4, 0.4, 0.8) mm.
Smoothing and region growing use the original image independently. Both
closings and both fields use the same 11,785-voxel grown mask.

| Operation | Python (ms) | C++ (ms) | Speedup | Agreement |
| --- | ---: | ---: | ---: | --- |
| Gaussian, σ = 0.8 mm | 23.86 | 17.70 | 1.35× | Max error 1.14e-13 |
| Seed (0, 0, 4) mm, inclusive 140 to 600 | 11.28 | 1.62 | 6.97× | Exact |
| Close, radius 0.8 mm | 20.09 | 5.13 | 3.92× | Exact |
| Close, radius 2 mm | 341.31 | 95.87 | 3.56× | Exact |
| Inside distance | 158.29 | 42.69 | 3.71× | Max error 4.45e-16 mm |
| Signed distance | 269.24 | 80.35 | 3.35× | Max error 7.11e-15 mm |

These timings describe one synthetic case. Results depend on input size,
spacing, density and hardware. The separate allocation peaks in the JSON
omit native buffers outside the Python allocator.


## Volume resampling

`preprocessing.resample`, `preprocessing.resample_to` and
`registration.resample_affine` use the same pull transform. This also
applies to the `resample` CLI and coarse-to-fine image workflows. The
caller supplies a **fixed-to-moving** LPS affine. The operation samples
the moving volume at each fixed voxel center. It does not estimate a
registration. The result has fixed geometry and the moving image kind.

The [C++20 header](../native/include/eonmed/resample.hpp) takes a matrix
and offset in **voxel units**. For source and destination index-to-LPS
matrices `S` and `D`, origins `s` and `d`, and a fixed-to-moving map
`p -> R p + t`, solve `S M = R D` and `S b = R d - s + t`. Then the
source index is `M i + b`. For a spacing change with identical orientation
and origin, use the diagonal ratio of destination to source spacing.

```cpp
#include <eonmed/resample.hpp>
#include <cstdint>

int main() {
    using namespace eonmed;
    // Change slice spacing from 2 mm to 1 mm and preserve both end planes.
    const AffineGrid grid{{1,1,5}, {{{1,0,0},{0,1,0},{0,0,.5}}}, {0,0,0}, 1e-12};
    const std::array<std::int16_t,3> source{-50,10,42};
    std::array<double,5> out{};
    resample_linear<std::int16_t>(source, {1,1,3}, grid, out, -1000.);
    return out[1]==-20 && out[3]==26 && out[4]==42 ? 0 : 1;
}
```

- Use disjoint input and output buffers, XYZ with Z contiguous. The
  trilinear output is float64. For masks and labels use
  `resample_nearest<T>` with input, fill and output of the same type.
  Segmentation IDs stay in their original integer representation.
- Points outside the closed voxel-center box receive a constant fill.
  The tolerance is supplied in source voxels, from zero to 1e−8.
  Coordinates within tolerance are clipped to the boundary. Half-voxel
  ties round toward the higher source index, even under reflection.
- For separable axes up to 65,536 entries the kernel tabulates neighbor
  offsets per axis. Oblique grids use direct coordinate evaluation.
  Neither path constructs a destination-sized array of 3D coordinates.
  The binding releases the GIL and caps a native result at 128 million
  voxels. The public API still checks its own voxel budget first.
- Python handles order 3, nearest sampling of unusual floating-point
  storage types and explicitly authorized larger outputs. In these cases
  the Python reference can run with the C++ backend selected.

### Synthetic resampling benchmark

Run `python -m scripts.benchmark_resampling`. The input is a transposed
161 × 161 × 31 synthetic crossing with 0.4 × 0.4 × 0.8 mm spacing. The
spacing case returns 161 × 161 × 61 voxels. The rigid case includes
rotation, translation and out-of-bounds fill. Each timing is the median
of five calls after warmup on Windows x64 with MSVC Release, Python
3.13.15, NumPy 2.5.5 and SciPy 1.18.1.

| Operation | Python | C++ | Result check |
| --- | ---: | ---: | --- |
| Isotropic int16 intensity | 132.47 ms | 34.59 ms | Zero maximum absolute difference |
| Oblique int16 intensity | 126.44 ms | 40.85 ms | Maximum absolute difference 1.71e−13 |
| Isotropic uint64 labels | 20.33 ms | 18.06 ms | Identical IDs |
| Oblique uint64 labels | 122.74 ms | 32.94 ms | Identical IDs |

The previous SciPy spacing implementation took 130.46 ms on the same
intensity volume. Timings include creation of the immutable result.
The label test includes distinct values above 2⁶³. Performance depends
on data layout, geometry and hardware.

## Planar and curved projections

The Python workflows construct the view geometry once. The
[binding](../native/src/sampling.cpp) dispatches float64, float32, int16,
uint16 and uint8 inputs to a common [C++20 sampler](../native/include/eonmed/slab.hpp).
The default Python backend uses SciPy. Both preserve the closed voxel-center
domain and support arbitrary finite signed depth offsets for a profile.

```cpp
#include <eonmed/slab.hpp>

int main() {
    using namespace eonmed;
    const std::array<std::int16_t,5> line{8,20,4,20,7};
    const Matrix inverse{{{1,0,0},{0,1,0},{0,0,.5}}};
    RaySampler<std::int16_t> rays(line, {1,1,5}, {0,0,0}, inverse, 1e-12);
    const std::array<double,5> offsets{0,-2,2,-4,4};
    const SlabProjection mip(offsets, Projection::mip, 0.);
    auto p = mip(rays, {0,0,4}, {0,0,1});
    return p.intensity==20 && p.peak_offset_mm==-2 && p.valid_count==5 ? 0 : 1;
}
```

Supply a physical origin, inverse spacing-direction matrix and index-space
boundary tolerance. Keep the XYZ voxels alive for the sampler lifetime.
The depth schedule starts at zero, followed by negative and positive pairs
of increasing radius, with 3 to 513 samples in total. Use a unit LPS normal
so that offsets are in mm. For signed sources pass the smaller magnitude
of the two extremes on opposite sides of zero as the last constructor
argument. For one-sided data or means use zero.

The sampler keeps up to 513 doubles per ray and never returns a depth
stack for a projection. The closest numerically tied peak wins, with
negative depth first at equal distances. Where opposite signs could
cancel, the tie bound uses the trilinear interpolation of absolute source
intensities at the two competing positions. A mean uses normalized samples
and compensated summation. Empty rays have zero count and NaN intensity.
Peak depth is NaN for means and empty rays. The Python workflow looks up
labels at the chosen depth, or at a supported center for the mean.

## Vessel enhancement

The [interactive viewer and CLI](MEDIMG_IMAGING_12_VESSEL_ENHANCEMENT.md)
share one implementation of scale selection, ROI bounds, memory limits and
seeded hysteresis. With `EONMEDIMAGE_BACKEND=cpp` a single call per scale
and block performs the derivatives, eigenvalue calculation and scoring.
The [binding](../native/src/frangi.cpp) validates the borrowed arrays and
releases the GIL during computation.

The standalone [header](../native/include/eonmed/frangi.hpp) is part of
`EONMed::eonmed_core`. The [consumer](../native/examples/consumer.cpp) shows
an installed build. A minimal independent call looks like this.

```cpp
#include <eonmed/frangi.hpp>

int main() {
    std::array<double, 9*9*3> tube{};
    for (int z = 0; z < 3; ++z) tube[(4*9+4)*3+z] = 1.;
    auto scores = eonmed::frangi_block(
        tube, {9,9,3}, {4,4,1}, {1,1,1}, {1.,1.,1.}, true, .1);
    return scores[0] > .7f ? 0 : 1;
}
```

Arguments in order are normalized data, input shape, output start, output
shape, three sigma values in voxels, bright polarity, normalized gamma and
an optional uint8 ROI on the output grid. The function returns a vector of
float scores in XYZ order with z contiguous. All input buffers must remain
stable throughout the call. The C++ block interface has no Python, ITK,
VTK or BLAS dependency.

- Supply finite float64 data with magnitude at most one. The Python caller
  subtracts the value closest to zero in the global intensity range and
  divides by the largest remaining magnitude. Divide the source gamma by
  the same magnitude. A constant input yields zero maps.
- For each axis divide the requested physical sigma by its spacing.
  The supported range is 0.5–16 voxels. Include a halo of four sigma
  rounded up on both sides. An extent within 1e−7 relative error of an
  integer uses that integer to tolerate rounded headers. Only the original
  image boundary should need reflected samples.
- Output blocks hold at most 524,288 voxels with at most 128 per axis.
  The padded dimensions are bounded by 258. Select the ROI **after**
  filtering so the source contributes across the ROI boundary.
- The solver uses cyclic Jacobi rotations on a scaled symmetric matrix.
  In ascending order of absolute eigenvalue, a sheet with a negligible
  second curvature or an ambiguous sign where λ₁ + λ₂ is near zero
  receives zero response. The tolerance is 64 times float64 epsilon
  times the largest absolute eigenvalue. Both paths compare float32
  scores in ascending scale order.

### Seeded candidate masks

After fusing all scales, call [candidate_mask](../native/include/eonmed/region_grow.hpp)
once on the **whole** float32 response. Thresholds include both endpoints.
Optional seeds are XYZ indices. The Python workflow resolves LPS coordinates
using the same half-voxel tie rule as label overlays. With no seeds the
algorithm grows from every strong voxel. With seeds every requested
component must include a strong voxel. Only face-sharing neighbors connect.

```cpp
#include <eonmed/hysteresis.hpp>

int main() {
    using namespace eonmed;
    const std::array<float,5> response{.2f,.4f,.8f,0.f,.9f};
    const Shape seeds[] = {{0,0,0}};
    std::array<std::uint8_t,5> mask{};
    candidate_mask(response, {1,1,5}, .2f, .8f, mask, seeds);
    return mask==std::array<std::uint8_t,5>{1,1,1,0,0} ? 0 : 1;
}
```

Provide a separate writable byte per voxel. While growing a component the
kernel encodes parent directions in that buffer, so the traversal needs
neither a recursive call stack nor a second full-size queue. On success
the only values are 0 and 1. Discard the buffer on failure. Responses
must be finite in [0,1], with at most 128 million voxels and 1024 seeds.
Python retains one immutable copy of the final mask.

### Reproducible timing

Run `python -m scripts.benchmark_enhancement` from a checkout with the
native extension installed. The benchmark warms each path, compares scores
within 1e−6 absolute tolerance and requires identical scale and candidate
maps. It then alternates order for five timed calls per path. Timing covers
three scales, fingerprinting and the seeded mask. File IO, phantom creation,
plotting and GUI rendering are outside the timer.

| Synthetic crossing, Windows x64, Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1, MSVC Release | Median |
| --- | ---: |
| Python reference | 3631.09 ms |
| C++ enabled | 1081.65 ms |

For this 161 × 161 × 31 example the measured speedup was 3.36×. Maximum
absolute response error was zero, with identical winning scales and 12,539
candidate voxels. Results depend on the input, hardware and system load.
The benchmark does not impose a timing threshold on CI.

Run `python -m scripts.benchmark_projections` for per-view and mask-update
costs on the same synthetic volume. Projections include an aligned label
overlay, 241 × 241 pixels and 41 depths over 16 mm. The threshold update
uses the same precomputed response for both backends. The benchmark
compares intensity to within 1e−11 absolute and 1e−12 relative tolerance
and requires equal coverage, peak depths, labels and candidate masks.

| Windows x64, API 5, five alternating calls per path | Python median | C++ median | Speedup | Traced peak MiB, Python / C++ |
| --- | ---: | ---: | ---: | ---: |
| Maximum intensity | 1027.29 ms | 193.73 ms | 5.30× | 26.03 / 2.60 |
| Minimum intensity | 879.60 ms | 177.88 ms | 4.95× | 26.03 / 2.60 |
| Mean intensity | 956.51 ms | 194.41 ms | 4.92× | 25.59 / 2.15 |
| Seeded mask update | 26.21 ms | 3.52 ms | 7.46× | 3.83 / 1.53 |

Peaks come from a separate warmed call under Python `tracemalloc`. They
include returned arrays and tracked temporary allocations. Native stack
space and untracked allocations are excluded. These backend comparisons
measure the current revision. They do not estimate the gain over an older
native build.

## Measurement

Run the benchmark from the repository root. It warms each implementation once and compares medians of five calls in the same process. It checks intensity agreement to 1e-12 absolute and relative tolerances, exact brush labels and exact contact reports. The brush case includes session initialization. The audit case includes both self checks, cross-surface contact, station containment and quality metrics, excluding track construction. These are synthetic CPU measurements, not GUI frame times or clinical validation.

| Linux x86-64, Python 3.12.16, NumPy 2.3.5, GCC 14.2 | Reference ms | C++ enabled ms |
|---|---:|---:|
| 3 × 257 × 257 oblique MPR, float32, no overlay | 41.87 | 9.92 |
| 40 mm brush on 128³ labels | 16.22 | 15.01 |
| Paired audit, 640 triangles each | 78.97 | 17.76 |
| Paired audit, 1600 triangles each | 263.87 | 50.15 |
| Paired audit, 3200 triangles each | 626.85 | 104.34 |

The speedup depends on data layout and hardware. Non-contiguous arrays and unsupported native scalar types may require contiguous copies or float64 conversion. The brush gain was small. No inference is made for a 10,000-face target or for patient data.
