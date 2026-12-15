# Pick a brush center on a label surface

Use a local WebGL 2 browser. The picker ships with the GUI package and loads no external scripts. Keep source volumes, derived geometry and proposals in controlled storage.

## Try it on the synthetic vessel

From the repository root use a new directory.

```sh
python -m pip install '.[gui]'
python -m scripts.section_demo pick-demo
eonmedimage gui
```

1. Select **Local segmentation editor**. Enter `pick-demo/labels.npz` for both paths to use the synthetic labels as a demonstration intensity image. For other data choose a separate aligned intensity image. Leave the default allowed IDs for this example. Review the inputs and load the session.
2. Enable **Pick brush center on a 3D surface**. Choose label 1. Only that label is shown. Drag to rotate, scroll to zoom, and click inside its silhouette. The initial view looks from anterior toward posterior, with left and superior positive on the screen. The direction readout follows rotations.
3. Inspect the surface hit, snapped center, voxel index and distance in millimetres. Check the three linked slices. The manual highlight control is independent of which label is being edited.
4. Set the destination to 3 and the radius to 1 mm. Click **Apply guarded 3D brush**. The source ID is locked to the selected label. All matching voxel centers inside the sphere can change, including deeper voxels. Other IDs are protected. This is a single spherical stroke, not continuous painting or a surface-only operation.
5. Undo or redo the stroke. Pick again after a change. Use **Save and verify proposal** with a new NPZ path. The original file stays unchanged. A proposal still needs separate anatomical review.

## How selection works

An orthographic WebGL view renders one complete, unclipped surface. The browser sends the view angles and normalized pointer location. The server projects the native mesh, selects the frontmost triangle at that point and interpolates its LPS position. It chooses the nearest matching voxel center among the eight corners of the containing cell using physical distance. The orange dot marks the click. Use the displayed coordinates and slices to check the snapped center. The stored proposal records the applied brush center, label transition, radius and edit history.

A missed ray, absent foreground, unmatched cell or stale surface cannot authorize a stroke. Selection is bound to the current session, label and edit revision. Resetting or rotating the view clears the point. If WebGL 2 is unavailable or reconstruction exceeds the existing preview limits, disable the picker and use the manual LPS control. The ordinary 3D preview, its cuts and its visibility settings do not affect picking. Surface closure at image borders can be artificial. No image interpretation or clinical validation is provided.
