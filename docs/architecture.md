# Architecture and numerical conventions

## Architecture review · December 2026

EONMedImage is a Python application with an optional C++20 computation layer.
The C++ headers also support independent host applications. The diagram
shows the principal dependency directions for the image workflows.

```mermaid
flowchart TD
    CLI["CLI"] --> Workflows["Image workflows"]
    GUI["Local workbench"] --> Workflows
    Workflows --> Sampling["Shared MPR and CPR sampler"]
    Sampling --> Ref
    Sampling --> Backend
    Workflows --> IO["Volume IO and exchange"]
    Workflows --> Core["ImageVolume, Spatial, identity and label indexing"]
    IO --> Core
    Workflows --> Ref["NumPy / SciPy reference"]
    Workflows --> Backend["Process backend selection"]
    Backend --> Binding["pybind11 extension, API 7"]
    Binding --> Native["C++20 headers"]
    SDK["C++ host"] --> Native
    ABI["Existing C ABI 1 operations"] --> Native
```

### Findings and changes

We compared the source at `33f34e2` with this revision. The import counts
below come from resolving module-level Python import statements in 238
package files and following their transitive internal dependencies. They
exclude local imports, dynamic dispatch and third-party packages. No cycle
was found in either top-level graph.

| Review finding | Change | Check |
| --- | --- | --- |
| A file digest or JSON writer imported reconstruction and initialized the optional backend through `exchange.bundle`. | Load surface code inside `export_bundle`. Load CLI dependencies in the command that needs them. | Modules transitively reaching reconstruction fell from 143 to 48, and those reaching backend selection from 170 to 86. |
| Volume IO, vessel processing and edit tools depended on the label editor for an image fingerprint. Seed handling depended on slab rendering. | Move fingerprinting and the half-voxel tie rule to `core.image`, retaining the old exports. | Direct dependents of `label_editor` fell from 11 to 2. Byte-order, geometry and legacy digest tests cover saved sessions. |
| Hashing an imported transposed volume materialized another full volume. | Stream non-contiguous voxels in canonical XYZ order using a bounded buffer. | On a 512 × 512 × 240 int16 synthetic transpose, traced temporary peak fell from 120 MiB to under 1 MiB with the same digest. This measures hashing alone. |
| The Python enhancement path allocated full symmetric tensors and ran a general eigensolver on eligible voxels. | Use a [single-scale C++ block kernel](MEDIMG_CPP.md#vessel-enhancement) with six derivative buffers and a symmetric 3 × 3 solver. | Analytic curvature, inverted contrast, short axes, partial tiles, disconnected ROIs and candidate masks are tested on both paths. |
| Single-view sampling had three implementations. Each view could copy the same transposed source, and the inspector could disagree with the displayed boundary pixel. | MPR and CPR supply geometry to [one sampler](../eonmedimage/slab.py). It prepares a source once and preserves the order of operations for each pixel and its profile. | Tests cover oblique corners, float16 inputs, floating binary masks, reflected axes and full uint64 label IDs. |
| Thick slabs transferred every depth to NumPy. A remote intensity outlier could give the wrong peak depth and overlay. | [Fuse sampling and projection](../native/include/eonmed/slab.hpp) and check ambiguous extrema against the local interpolation weights. | Compare both backends on 513 depths, partial coverage, exact label provenance and both signs of a distant outlier. |
| Two global propagations and validation of already-boolean arrays increased peak memory during seed edits. | [Six-connected C++ traversal](../native/include/eonmed/region_grow.hpp) uses the output as workspace. Boolean masks retain the immutable copy without redundant membership tests. | Randomized SciPy comparisons, seams at 64 and 128 voxels and a 250,000-voxel chain exercise connectivity and stack safety. |
| Preprocessing and affine registration computed different index maps. Roundoff could discard boundary planes and conversion to double could corrupt large labels. | Both use [one physical pull map and typed resampling](MEDIMG_CPP.md#volume-resampling). Extension loading is local to eligible operations. | Identity on a reflected grid, anisotropic spacing changes, exact uint64 fill, oblique labels, singleton slices and coarse localization are tested on both backends. |
| Centerline clearance, vessel wall distances and mask cleanup use the same physical metric. | Extract a [separable distance transform](../native/include/eonmed/distance.hpp). Select the target class and exterior policy at the caller. | Exhaustive small masks, anisotropic spacing, face contacts and independent footprint comparisons cover both morphology paths. |

The `--version` command loaded 596 modules before these changes and 228
afterwards on Windows with Python 3.13. The tests enforce which stacks stay
unloaded rather than assuming identical module counts on every interpreter.
Run the focused checks from the checkout with the native package installed.

```sh
python -m pytest -q tests/test_cli_imports.py tests/test_image_primitives.py tests/test_native_vessel_enhancement.py tests/test_vessel_enhancement_physics.py tests/test_native_candidate_mask.py tests/test_native_slab_projection.py tests/test_reformat_sampling.py
python -m scripts.benchmark_enhancement
python -m scripts.benchmark_projections
python -m pytest -q tests/test_native_resampling.py
python -m scripts.benchmark_resampling
python -m pytest -q tests/test_native_gaussian.py tests/test_native_region_grow.py tests/test_native_morphology.py
python -m scripts.benchmark_filters
```

### Sampling and segmentation boundaries

The planar and curved workflows own the pixel layout, path frames, review
metadata and file format. The sampler owns storage order, voxel support,
interpolation, projection and nearest-label lookup. Transposing ZYX storage
for a native call reverses the rows of the inverse transform for intensities.
The label overlay continues to use the original XYZ geometry. A profile
requests every sample through `scan`. A projected view requests only the
reduced fields through `project_slab`. Both call the same C++ ray sampler.

Vessel enhancement retains scale scheduling and LPS-to-index conversion in
Python. Its native kernels receive numeric buffers, dimensions, filter
parameters and optional voxel indices. No GUI state, clinical identifiers,
filesystem paths or Python objects enter the C++ headers. C++ consumers can
include the same headers independently of the pybind11 module.

[Smoothing and segmentation](MEDIMG_IMAGING_13_FILTERS.md) use that same
boundary. Resampling, Gaussian filtering and region growing dispatch typed
buffers through one binding helper. The iterative region grow shares its
traversal with vessel candidate selection and stores parent links in the
output mask during the search. The Python adapter reverses axes and
associated seed indices, widths or spacings together for ZYX storage.
Physical distances require only spacing because the direction matrix is
orthonormal. The centerline caller retains its own exterior convention.

### Remaining coupling and tradeoffs

- A signed field needs two double volumes during native computation.
  Large-radius morphology reuses a single distance field for both passes.
  The public Python operations use SciPy above 128 million voxels. Plan
  for the memory of the entire grid, including host-side copies.

- Many callers still import the small file utilities through
  `exchange.bundle`. Keep its import path lightweight. A later module split
  should preserve the existing writer's serialization and digest semantics.
- The AI model contract explicitly canonicalizes little-endian bytes.
  Image and edit-session identities preserve the original dtype byte order.
  Merging these without a versioned migration could invalidate existing evidence.
- Corrected border coverage and floating-point evaluation order may change
  the byte fingerprint of a resampled volume. Use the same backend when
  replaying a workflow. Recompute affected cached predictions and evidence
  from their original inputs if an identity check fails.
- Vessel enhancement processes blocks but still allocates full response and
  scale volumes. Six-neighbor candidate selection uses a global mask because
  connected components can cross tile boundaries. Large inputs may require
  cropping. A disk-backed implementation needs an explicit cross-tile
  connectivity test before it can replace this path.
- Backend choice is process-wide. Set it before importing imaging kernels.
  GUI sessions do not independently switch implementations. C and .NET
  clients retain their existing ABI 1 calls. The new projection, block filter
  and mask operations are available through C++ headers and the Python extension.

## Ownership

- EONMedImage: DICOM/volume ingestion, physical geometry, preprocessing, segmentation, path and contour modeling, anatomical semantics and an exchange package.
- EONMesh: surface repair and meshing, remeshing, sizing and flow/solid interfaces. It is not a required dependency of EONMedImage.
- EONSim-new: numerical CFD/FSI/FEM solver and SI units. Neither imaging library nor viewer is linked to the solver.

The design is informed by Slicer's MRML and vtkSegmentationCore (https://github.com/Slicer/Slicer), SimVascular's Imaging/PathPlanning/Segmentation/Geometry/PythonAPI (https://github.com/SimVascular/SimVascular), and CRIMSON's VesselTree and solid-kernel separation (https://github.com/carthurs/CRIMSONGUI). No upstream source is copied into this baseline. Upstream licensing and dependency versions must be reviewed independently.

## Coordinate contract

All NumPy arrays are indexed `[x,y,z]` in voxel order. Every geometry coordinate is patient **LPS in mm**. For index vector i, x = o + D diag(s) i. Direction D is orthonormal, spacing positive. Reflections are allowed and the marching-cubes winding accounts for direction determinant. Shear is rejected, never silently dropped. The SimpleITK adapter transposes z,y,x arrays on entry and exit; SimpleITK handles file-space conventions. DICOM ImageOrientationPatient supplies the column-index and row-index directions respectively, with PixelSpacing [row,column]. Slice spacing derives from ImagePositionPatient projected onto their cross product, not SliceThickness. ImageVolume does not store original tags, IDs or file paths.

Resampling maps each destination index into the source index via the full affine.
Labels use nearest-neighbor interpolation and scalar intensities support linear
and cubic interpolation. Gaussian sigma and filter scales are in mm. The
original `preprocessing.vesselness` and morphological level set require
isotropic input. [Multiscale vessel enhancement](MEDIMG_IMAGING_12_VESSEL_ENHANCEMENT.md)
uses per-axis physical spacing on the source grid. Cropping shifts the origin
to the first retained voxel and preserves spacing and direction.

## Segmentation and reconstruction

Segmentation keeps independent binary masks on a common reference grid (overlap is allowed). Flattening requires disjoint masks and raises on overlap. A segment's surface is generated from its mask on demand, avoiding stale caches. The initial methods are inclusive threshold, six-connected seeded region growing and morphological geodesic active contour. The latter is a discrete morphological approximation, not a newly implemented PDE solver.

Marching cubes extracts the half-voxel isosurface after one-voxel background padding. A cropped image's artificial closed end is not necessarily an anatomical wall. Explicit user-specified cut planes create openings. Edge incidence, connectedness and degeneracy are checked locally; EONMesh must still perform exact downstream self-intersection and full surface admissibility tests. No implicit smoothing or topology-changing repair is applied.

## Vascular models

The image path backend computes a physical Euclidean distance transform and searches the mask with six-neighbour MCP geometric cost proportional to 1/r². Voxel radii approximate distance to background, not measured wall thickness or guaranteed maximum-inscribed spheres. Endpoints must lie in the mask. VMTK is a separate, explicit surface backend; it is not a fallback. Path samples, radius and section frames are in mm.

For a discrete path, averaged tangents and parallel-transport frames avoid Frenet instability on straight portions. Reslice uses the full image affine. Contour extraction requires one closed non-self-intersecting section; ambiguous branches are rejected rather than silently selected. Lofting resamples polygon arc lengths, aligns cyclic correspondence and constructs a piecewise-linear open triangular surface. General multi-branch fusion and NURBS CAD reconstruction are future extensions. Branch relations and outlet semantics are explicit; branch endpoints must join within a tolerance. The tree is a rooted acyclic topology, not a general circulation graph.

## Scope limits

The local workbench, optional AI workflows, phase-contrast MRI import and
vascular modeling are separate consumers of the imaging and exchange layers.
Research outputs require independent review. Validation on synthetic images
does not establish clinical accuracy, de-identification or anatomical correctness.
Optional integrations require their own runtime tests.
