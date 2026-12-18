# Branch surfaces and terminal closures

Run the following in a checkout with a fresh example directory.

```sh
python -m pip install '.[gui,geometry]'
python -m scripts.branch_demo ports-demo
eonmedimage gui
```

1. In **Centerline branch editor**, load label 1 from the absolute path to `ports-demo/branches.npz`. Review the local file first. Enable **Enter seeds in LPS millimetres**. Set source `0 0 5`, then add targets Left at `-22 0 53` and Right at `22 0 53`.
2. Extract centerlines and inspect the shared trunk and junction. Enable **Reconstruct branch ports**. Use 6 mm and **Build branch surface**. The segmented wall retains the junction. Only the source and terminal targets generate cuts. Interior targets remain in the tree.
3. The source suggests a single inlet. Other leaves default to outlets. The role selector changes metadata and preview colours without reversing any normals or changing path direction. Red marks the selected inlet, blue marks outlets. Verify these roles independently. No flow direction is measured.
4. Remove ports from **Close selected ports** to leave their loops open. Review area, perimeter, position and the remaining openings before download. Changing roles or closures requires fresh review. Editing seeds requires another extraction and reconstruction.
5. **Download branch surface ZIP** includes the original centerline proposal, the selected surface and a manifest with SHA-256 digests. VTP cell data stores the original LabelID and ModelFaceID (wall 0, caps numbered from 1). Open ports retain loop indices in the manifest. These zero-based indices refer to the exported VTP points. Plane coordinates use LPS millimetres. The loop sequence describes connectivity. Use the outward normal field for orientation.

For an open fluid wall, select **EONMesh geometry → Open wall** and follow the [branch handoff tutorial](MEDIMG_BRANCH_HANDOFF.md). To generate separate caps for all terminals, see [Closed VTP](MEDIMG_CAPPED_BRANCH.md). Only the original branch surface ZIP follows the individual preview cap selections.

## Limits

The inset is distance along a six-connected voxel path. The default outward direction uses a chord sampled at half and one-and-a-half times the inset. Keep the latter inside every terminal segment. An optional signed LPS axis must point outward relative to this chord. By default a plane within 0.00001 mm of a vertex moves outward by 1% of the smaller of the minimum voxel spacing and the inset. **Keep exact cut planes** disables this offset. The manifest stores the actual plane.

Each plane clips the entire isolated surface. Cuts must preserve the other centerlines and leave one connected wall with one simple opening per port. Ambiguous cuts, unresolved directions and loops over 2048 vertices stop reconstruction. Adjust the seeds or inset. Choose a label with adequate image margin and inspect for unseeded branches. The tool does not discover missing branches or recover anatomy outside the scan.

Before offering partial closure the tool validates a fully capped copy for oriented manifold connectivity and positive signed volume. This is a topology check. Inspect triangle quality and potential global intersections separately. Synthetic research testing only.
