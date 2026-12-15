# Centerline branch editor

## Try the synthetic bifurcation

From the repository root, generate a new example and launch the local workbench.

```sh
python -m pip install '.[gui]'
python -m scripts.branch_demo branch-demo
eonmedimage gui
```

1. Choose **Centerline branch editor**, open `branch-demo/branches.npz`, keep label 1 and confirm local review. Click **Load vessel label**.
2. Click near the lower end of the vessel and choose **Set source**. Drag to rotate. Scroll to zoom. The picker selects the first visible surface and snaps to a matching voxel. This places a seed near the wall. To set interior points, enable **Enter seeds in LPS millimetres** instead.
3. Click one upper branch, enter a unique target name and choose **Add target**. Repeat for the second branch. Use **Extract centerlines**. Inspect the routes, junctions and shared length. The original label is unchanged.
4. Choose an existing target to move or remove. After an edit or undo, extract again before downloading. Changing a point discards the previous results. Reload the label to begin a new session.
5. Choose **Download centerline proposal**. Keep the JSON in controlled storage. Inspect seed positions and path geometry before using a path in the [section explorer](MEDIMG_IMAGING_10A_EXPLORER.md). The `paths` array preserves target insertion order. Use its zero-based index in a separately reviewed section specification with aligned masks.

For reproducible interior seeds, enter the following coordinates in manual mode. These values differ from surface clicks.

| Role | LPS coordinates in mm |
|---|---|
| Source | 0 0 5 |
| Target A | -22 0 53 |
| Target B | 22 0 53 |

Each source-to-target grid path measures 70 mm. On the tested local backend the shared trunk measured 24 mm, giving 116 mm of distinct grid edges. Equal-cost path choices may differ. The measured grid junction is not a prescribed anatomical bifurcation.

## Reading the proposal

The editor uses the existing six-neighbor minimum-cost image paths with inverse squared distance-transform clearance. Oblique grid paths have a staircase effect. Distances to background voxel centers are not independently measured lumen radii. No interpolation or smoothing is performed. A target on another path remains an explicit interior node.

The export includes the source volume fingerprint, exact label ID as a string, path samples and clearance estimates, and a tree of nodes and directed segments. Each segment is counted once in `unique_length_mm`. Each complete path includes its shared prefix. An invalid seed edit is rejected without changing the previous seeds. Extraction rejects disconnected endpoints and conflicting predecessor chains. The result is an unreviewed research proposal.

Use up to 8 million voxels, 32 distinct targets and 100,000 total path samples. The last 64 seed edits can be undone. The independent surface display limits still apply. Manual LPS placement remains available when the surface cannot be rendered.
