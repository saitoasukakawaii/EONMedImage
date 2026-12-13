# Architecture and numerical conventions

## Ownership

- EONMedImage: DICOM/volume ingestion, physical geometry, preprocessing, segmentation, path and contour modeling, anatomical semantics and an exchange package.
- EONMesh: surface repair and meshing, remeshing, sizing and flow/solid interfaces. It is not a required dependency of EONMedImage.
- EONSim-new: numerical CFD/FSI/FEM solver and SI units. Neither imaging library nor viewer is linked to the solver.

The design is informed by Slicer's MRML and vtkSegmentationCore (https://github.com/Slicer/Slicer), SimVascular's Imaging/PathPlanning/Segmentation/Geometry/PythonAPI (https://github.com/SimVascular/SimVascular), and CRIMSON's VesselTree and solid-kernel separation (https://github.com/carthurs/CRIMSONGUI). No upstream source is copied into this baseline. Upstream licensing and dependency versions must be reviewed independently.

## Coordinate contract

All NumPy arrays are indexed `[x,y,z]` in voxel order. Every geometry coordinate is patient **LPS in mm**. For index vector i, x = o + D diag(s) i. Direction D is orthonormal, spacing positive. Reflections are allowed and the marching-cubes winding accounts for direction determinant. Shear is rejected, never silently dropped. The SimpleITK adapter transposes z,y,x arrays on entry and exit; SimpleITK handles file-space conventions. DICOM ImageOrientationPatient supplies the column-index and row-index directions respectively, with PixelSpacing [row,column]. Slice spacing derives from ImagePositionPatient projected onto their cross product, not SliceThickness. ImageVolume does not store original tags, IDs or file paths.

Resampling maps each destination index into the source index via the full affine. Nearest-neighbor for labels/masks; linear and cubic interpolation for scalar intensities. Gaussian sigma and Frangi scale are in mm. Frangi and the morphological level-set backend require isotropic input. Crop preserves physical origin and direction. Resampling has a configurable voxel budget; large volumes should be cropped first.

## Segmentation and reconstruction

Segmentation keeps independent binary masks on a common reference grid (overlap is allowed). Flattening requires disjoint masks and raises on overlap. A segment's surface is generated from its mask on demand, avoiding stale caches. The initial methods are inclusive threshold, six-connected seeded region growing and morphological geodesic active contour. The latter is a discrete morphological approximation, not a newly implemented PDE solver.

Marching cubes extracts the half-voxel isosurface after one-voxel background padding. A cropped image's artificial closed end is not necessarily an anatomical wall. Explicit user-specified cut planes create openings. Edge incidence, connectedness and degeneracy are checked locally; EONMesh must still perform exact downstream self-intersection and full surface admissibility tests. No implicit smoothing or topology-changing repair is applied.

## Vascular models

The image path backend computes a physical Euclidean distance transform and searches the mask with six-neighbour MCP geometric cost proportional to 1/r². Voxel radii approximate distance to background, not measured wall thickness or guaranteed maximum-inscribed spheres. Endpoints must lie in the mask. VMTK is a separate, explicit surface backend; it is not a fallback. Path samples, radius and section frames are in mm.

For a discrete path, averaged tangents and parallel-transport frames avoid Frenet instability on straight portions. Reslice uses the full image affine. Contour extraction requires one closed non-self-intersecting section; ambiguous branches are rejected rather than silently selected. Lofting resamples polygon arc lengths, aligns cyclic correspondence and constructs a piecewise-linear open triangular surface. General multi-branch fusion and NURBS CAD reconstruction are future extensions. Branch relations and outlet semantics are explicit; branch endpoints must join within a tolerance. The tree is a rooted acyclic topology, not a general circulation graph.

## Scope limits

No GUI, AI, automated clinical annotation, wall thickness inference, nonrigid registration, PC-MRI or patient-specific dissection modeling. There is no guarantee of clinical accuracy, clinical de-identification or anatomical correctness. Optional dependency and downstream tests must be executed, not merely collected.
