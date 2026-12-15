# Working with both lumina

Start with the [curved example](MEDIMG_IMAGING_10I_TRACK.md). Select stations 0–10 and trace once. Switch **Lumen to trace** to change the active side. Each side retains its own anchors and 16-step undo history. Retracing, changing the centerline or reloading the case discards the pair. Apply draft handles before changing sides or stations.

## Inspect, correct and review

1. Violet is the other applied contour. Drag a white handle into it. The current section turns red on edge contact or containment. This browser preview checks only the two planar polygons. It cannot clear the 3D surface.
2. **Apply and propagate** recomputes the active surface. The workbench checks both applied surfaces, including self-contact and overlap at sampled stations. Contact remains editable. The warning identifies example intervals and affected sections. Use **Undo propagation** on the active side to reverse an edit.
3. **Smooth this station** averages adjacent handles around the ring once at the selected strength, then rescales around the mean of the vertices to preserve polygon area. It anchors the neighbouring sections at their current positions, which also limits later propagation. The operation commits only if the whole pair passes. Area preservation does not ensure anatomical accuracy.
4. **Reduce all active edits to clear contacts** tests 75%, 50%, 25% and finally 0% of all active anchor displacements relative to their original outlines. The first passing pair is applied as one undoable step. Zero removes all active corrections. No passing trial leaves both surfaces unchanged. This rollback can affect the entire active range. It cannot repair defective source masks.
5. Review both surfaces. The inspection JSON contains the active side only. **Check and prepare track ZIP** exports both current tracks in each selected format plus the two JSON records and a manifest. Both STL meshes undergo additional contact checks after float32 conversion. See [quality checks](MEDIMG_IMAGING_10J_QUALITY.md) for tolerances and limitations.

If the opposite mask has no single valid contour throughout the requested range, single-lumen inspection remains available. Use a shorter continuous range for paired work. The surfaces remain open. The tools use synthetic research validation and do not determine clinical acceptability.
