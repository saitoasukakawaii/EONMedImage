# MEDIMG-CPP-01–32 · incremental native migration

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

See [vascular examples and verification](MEDIMG_CPP_VASCULAR.md) for CPP-13–16. The extension requires API 3 (native package 0.3.0). Upgrade with `python -m pip install --upgrade ./native`. The standalone C ABI is still version 1.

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
