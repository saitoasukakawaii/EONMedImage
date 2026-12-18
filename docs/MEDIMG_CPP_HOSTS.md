# Oblique plane sampling in host applications

The installed [C header](../native/include/eonmed/sdk.h) exposes `eonmed_mpr_f64`. Each call returns one square physical plane, its valid-pixel mask and optionally a same-grid label overlay. The existing batch sampler and ABI version 1 remain unchanged. Rebuild and deploy the header and shared library together because older ABI 1 libraries lack the new symbol.

## Run the examples

Build and install the SDK from the repository root. The C and C++ tests require CMake and a C++20 toolchain. The [managed example](../native/examples/dotnet/Program.cs) uses .NET 10. It copies the installed library into its output directory. It runs independently of the EONStudio UI.

```sh
cmake -S native -B build/sdk -DCMAKE_BUILD_TYPE=Release
cmake --build build/sdk --config Release
ctest --test-dir build/sdk -C Release --output-on-failure
cmake --install build/sdk --config Release --prefix installed-sdk
dotnet run --project native/examples/dotnet -c Release
python -m pip install .
python -m native.bridges.mpr_parity installed-sdk
```

For a different install prefix, pass `-p:EonMedPrefix=/absolute/path` to `dotnet run`. The [P/Invoke wrapper](../native/examples/dotnet/Mpr.cs) checks array lengths and shape before entering the C API. The [Python comparison](../native/bridges/mpr_parity.py) loads the installed library directly and uses the Python reference on ten synthetic cases with and without labels. It compares intensity with absolute and relative tolerances of 1e-12 and checks every validity flag and label exactly. The rotated half-voxel cases additionally check labels against known voxel indices.

## Input conventions

- Supply contiguous finite float64 intensity data in XYZ order, with Z fastest. An optional co-registered uint64 volume must have identical dimensions. Labels never pass through a floating-point conversion. Omit both label arrays together with a zero label count.
- The row-major 3×3 inverse maps the difference between a physical point and the origin to continuous voxel indices. For image direction matrix `D` and spacing `s`, use `inverse(D @ diag(s))`. Reflections and anisotropic spacing are allowed. Shear is unsupported.
- Use a right-handed orthonormal plane basis in row-major storage. Its columns are the directions of increasing column, increasing row and the plane normal. Set `n = ceil(half_width_mm / pixel_step_mm)` with a minimum of 1 and a maximum of 512. Pixel `(n,n)` lies at the specified LPS center. A pixel at row `r`, column `c` is offset by `step * ((c-n)*right + (r-n)*down)` mm.
- Each output needs at least `(2*n+1)^2` elements in row-major order. Counts are in elements. Pass aligned buffers with disjoint outputs and keep all inputs stable throughout the call.

## Output and errors

Trilinear intensity and nearest labels use the closed voxel-center domain with boundary tolerance `64 * DBL_EPSILON * max(1, max(shape) - 1)` in index units. The Python and C plane samplers round half-index ties up. Each label coordinate within the smaller of the boundary tolerance and 1e-8 voxels of a half index is treated as a tie. This handles round-off on rotated grids while preserving the original coordinate for trilinear interpolation.

A valid pixel has byte value 1. Outside pixels have NaN intensity, validity 0 and label 0. Even a completely out-of-view plane returns `EON_OK`. Use the validity mask to distinguish padding from a real background label.

Invalid geometry, capacity, overlapping output ranges or nonfinite sampled values cause `EON_INVALID`. Internal errors return `EON_INTERNAL`. Errors leave all output pixels unchanged. The sampler checks only the interpolation support it reads. Validate the input volume on ingestion. For strict all-or-nothing point batches continue using `eonmed_sample_f64`.
