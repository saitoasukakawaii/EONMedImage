# Propagating lumen contour corrections

From the repository root with an unused directory, run

```sh
python -m pip install '.[gui]'
python -m scripts.section_demo section-track-demo
eonmedimage gui
```

1. Choose **Vessel section explorer**. Load the absolute path to the generated `section-track-demo/spec.json` after reviewing the paths and masks. Use the original reviewed centerline. Applying a path change clears the current track.
2. Enable **Edit and propagate lumen contours**. Choose one lumen, keep stations 0 through 10 and click **Trace sections**. Each new trace replaces the previous pair. Switch the lumen selector without retracing to retain edits. The dedicated **Correction station** slider is independent of the original profile viewer.
3. To restrict changes to the middle of this segment, use **Pin original contour here** at both stations 0 and 10. Select station 5. Drag a white handle, then choose **Apply and propagate**. Gold shows the original polygon, cyan shows the editable outline. The right preview shows the applied surface, current ring in red and other anchors in gold.
4. Check the intervening sections. **Revert handles** discards pending drag edits. Switching correction stations also discards pending handles. **Undo propagation** rolls back an applied edit or pin, up to 16 steps. If a proposed ring fails validation, the existing applied track stays unchanged.
5. Review all rings and the open surface, acknowledge review and download the track JSON. Store the export securely. The original mask, area profile and separate mask-surface download remain unchanged.

## Geometry and interpretation

Each of 2–64 consecutive sections must contain one closed, unambiguous boundary of the chosen lumen. Missing samples, holes, multiple components and invalid profile sections block reconstruction. Select a shorter continuous range if necessary.

The editor simplifies each half-label contour, resamples 32 perimeter points and cyclically aligns neighbouring centered rings in transported section coordinates. It linearly interpolates anchor displacements in local u and v by physical arc length. Outside the outer anchors the nearest correction is held constant. With one anchor the correction affects the whole range. Pinning an original ring sets zero displacement there.

The file contains LPS coordinates in millimetres, source mask hashes, the path, ring coordinates, anchor flags and zero-based triangle indices. Two triangles connect each pair of corresponding edges. Eleven sections produce 352 vertices and 640 triangles with two open ends. Polygon areas can differ from the original pixel-count measurements.

Review correspondence carefully near bends and rapid shape changes. The checks cover polygon validity, overlap with the selected label and open surface topology. They do not exclude global surface intersections, collisions with other labels or incorrect anatomical correspondence. No branch merging, capping or clinical validation is provided.

For a separate contact screen and mesh download after review, see [open surface checks](MEDIMG_IMAGING_10J_QUALITY.md).
