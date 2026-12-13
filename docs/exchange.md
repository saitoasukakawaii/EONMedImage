# MedicalGeometryBundle v1 / EONMesh adapter

Target contract: EONMesh main revision `776b7be71d05ee36279392ed526c6c0835c68453`, from its `docs/workflow.md`, `eonmesh/config.py`, `eonmesh/surface_prep.py`, `examples/surface-fsi.json`. Repository: https://github.com/saitoasukakawaii/EONMesh/tree/776b7be71d05ee36279392ed526c6c0835c68453

## Directory

```
bundle/
  manifest.json          # schema/version + relative SHA256 file map
  spatial.json           # LPS, mm
  anatomy.json           # opening ID, physical center, area, tag, name
  provenance.json        # software version + controlled operation names
  quality.json           # topology/area statistics
  eonmesh.json           # EONMesh v1 recipe
  geometry/lumen.obj     # open triangular model; millimetres
  geometry/lumen.vtp     # optional VTK visualization
```

The package never copies input DICOM tags, source file paths, images or patient IDs into the bundle. User-supplied port names and geometry itself still require privacy review. It is not automatically safe to publish. Use a new output directory; stage and checksum before publishing. `check_bundle` checks path traversal, symlinks, complete file coverage, hashes and core metadata consistency. SHA256 provides integrity, not authenticity; a party that changes both files and manifest can recompute the hashes. The bundle is not a signature or clinical validation.

## Port labels

The open surface must be one connected component with simple planar boundary loops. IDs follow EONMesh's centroid x/y/z ordering after lexicographic vertex sort. Port center matching is bijective and requires an explicit tolerance, unique names and labels: one inlet 1, one or more outlets 2 or 100+. No anatomical flow direction is inferred. The `openings` command prints the port locations before `bundle` generation. EONMesh's `inspect` output is still authoritative at downstream import; recheck port IDs after any geometry edit.

VTP stores physical coordinates in this baseline; the actual EONMesh recipe uses OBJ with explicit ports. Do not rely on STL to carry labels. Closed labeled VTP is supported by EONMesh but is not the initial EONMedImage recipe route. Wall extrusion is optional and marked user-assumption. EONMesh handles end caps, tetrahedral generation, self-intersection checks and mm→m conversion exactly once. Material, loads, mesh convergence and CFD/FSI solve are outside this adapter's acceptance.

A downstream CI job installs EONMesh at the above commit with `surface` dependencies and runs `inspect`, `build`, and `check` on a synthetic tube. It additionally reads `fluid.msh` to independently assert Tet4 existence, inlet/outlet/wall tags and metre coordinates. This actual downstream test is skipped in a local environment without these dependencies; no claim of meshing success is made before it runs.
