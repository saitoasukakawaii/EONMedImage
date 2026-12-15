# Continuous surface strokes and erasing

## Try the synthetic example

Follow the [surface picker setup](MEDIMG_IMAGING_10C_PICKER.md) through loading the local edit session.

1. Enable **Pick brush center on a 3D surface**, choose foreground label 1, and check **Draw continuous stroke**. Shift-drag to rotate. Scroll to zoom.
2. Set the physical brush radius, for example 1 mm. Select a different allowed destination ID, or enable **Eraser** to use background label 0. Erasing requires 0 in the allowed label dictionary.
3. Drag a short trace inside the visible silhouette. The orange line is the pointer path. Release to check the predicted number of distinct changed voxels, label transition and endpoint in the linked slices. The line does not show the full 3D footprint.
4. Redraw to replace the pending stroke or reset the view to discard it. Only **Apply guarded 3D brush** writes the change to the session. A physical sphere sweeps between snapped voxel centers. It may affect deeper voxels within its radius. Only the selected original label changes.
5. Undo or redo the entire drag at once. Save and verify to a new local NPZ. The original volume stays unchanged. Review the resulting anatomy separately.

## Reproducibility and limits

The server samples the projected trace at an interval no greater than half the minimum voxel spacing and intersects the isolated front surface. Consecutive identical voxel centers are collapsed. A missed ray or a jump larger than one voxel on any axis rejects the entire stroke. Rotate the model or split a long trace if necessary.

A stroke uses at most 256 pointer and densified samples each. The session records up to 4,096 stroke centers. Bounding-box work limits are one million voxel candidates per segment and sixteen million per stroke. The existing cumulative edit budget counts overlapping voxels once per stroke and does not refund undone changes. No partial stroke is applied when validation fails.

The proposal records the ordered native voxel indices, radius in mm, label IDs, boundary clipping and unique change count. Verification reconstructs the physical sweep against the fingerprinted original grid without a browser. Existing point-brush proposals remain readable. Older releases without stroke support cannot replay the new events. This workflow is for local research editing only.
