# From reviewed terminal cuts to EONMesh

The branch editor exports an open lumen and labelled openings using the [MedicalGeometryBundle v1 contract](exchange.md). The example below uses a manufactured Y vessel. Keep real images, geometry, seed coordinates, names and replay files in controlled local storage.

## Try the synthetic case

From an EONMedImage checkout, install the optional GUI and VTK or use the [C++ backend](MEDIMG_CPP.md) for headless reconstruction without VTK.

```sh
python -m pip install ".[gui,geometry]"
python -m scripts.branch_demo branch-demo
eonmedimage branch-bundle branch-demo/branches.npz examples/branch_bundle.json branch-geometry
eonmedimage check branch-geometry
```

The command prints the original branch ID, terminal name, opening ID, tag and rim centroid in LPS millimetres. Use a fresh output directory for each export.

| Terminal | Branch ID | Opening ID | Boundary tag | Outward normal |
|---|---:|---:|---:|---|
| Left | 2 | 1 | 100 | −X |
| Source | 1 | 2 | 1 | −Z |
| Right | 3 | 3 | 101 | +X |

These are synthetic target names. Interpret positions using physical LPS axes. Opening IDs follow the lexicographic ordering of the mean coordinates of each rim's vertices. The path point on a plane can be offset from this mean. The selected inlet gets tag 1. Outlets get 100, 101, … in original branch ID order. Changing the inlet can reassign outlet tags. Check downstream boundary conditions again after each change.

## Workbench

1. Run `eonmedimage gui`. In **Centerline branch editor**, load label 1 from the absolute path to `branch-demo/branches.npz`. Enter the source at `0 0 5` and targets **Left** at `-22 0 53` and **Right** at `22 0 53`. Extract the centerlines.
2. Enable **Reconstruct branch ports**. Set inset to **5.75 mm** and smoothing cycles to **0**. Enable **Choose LPS cut axes**, set Left to **-X**, Right to **+X** and leave Source on **Path chord**. Build the surface. Each override changes the actual cut and must point outward relative to the path chord. Review the three rims, areas, direction and retained wall.
3. Choose Source as inlet. Under **EONMesh geometry**, compare the boundary tags to the table and use a target of **1 mm³**. Confirm the review to download the ZIP and a separate replay JSON. Changes to cuts, smoothing, roles or target volume require another review. **Close selected ports** affects only the [VTP preview and download](MEDIMG_IMAGING_10L_PORTS.md).
4. Extract the geometry ZIP to a new directory. Keep the replay JSON outside it. EONMesh checks the exact file inventory. The wall in `geometry/lumen.obj` remains open at every terminal. This workflow supplies fluid geometry only.

To reconstruct the same bundle from a download, run the following with the same input and backend.

```sh
eonmedimage branch-bundle branch-demo/branches.npz branch-replay.json replay-geometry
```

Replay verifies the settings, source volume including spatial metadata, and exact ordered wall vertices and triangles. The checksums detect changes but do not authenticate the author. Rebuilds with different libraries, traversal order or floating-point results can fail replay. Review the new geometry before using it. For a new case start with [the manual specification](../examples/branch_bundle.json), review every parameter and use unique names. `Source` is reserved. Only terminal targets can be inlets or take axis overrides. Omitting `cut_axes` keeps the original path-based cuts.

## Downstream verification

Use EONMesh with the `surface` extra. The branch integration test targets revision `daab262aae84a7f3e9be9fda4c424514cbd516f7`. EONMesh closes the openings, converts mm to m, and verifies the volume and boundary areas.

```sh
eonmesh medical-check branch-geometry
eonmesh medical-build branch-geometry -o branch-mesh
eonmesh check branch-mesh
```

With both repositories installed, set `EONMESH_BRANCH=1` and run `python -m pytest -q tests/test_branch_bundle.py`. The test reads back the mesh and checks tetrahedra, tags and physical areas at each opening.

On Windows x64 with TetGen 0.8.4 and the C++ image backend, the example produced 53,852 nodes and 217,974 Tet4. Inlet area was 48.5 mm² and outlet areas were 71.5 mm² each. The fifth percentile mean ratio was 0.4151 and the minimum was only 0.00466. Inspect the low-quality elements and local sizing before considering a solve. The target volume is a mesher setting. Actual volumes can exceed it.

The original 6 mm oblique demo passed geometry import but failed the downstream Tet4 check with an inverted cell near a cap. For this case see [exact planes with pre-triangulated caps](MEDIMG_CAPPED_BRANCH.md). A successful geometry check alone cannot qualify a mesh. The explicit axis choices in this example change the cut geometry. Use them only where appropriate. No automatic recutting, FSI wall construction, solver run or clinical validation is performed.
