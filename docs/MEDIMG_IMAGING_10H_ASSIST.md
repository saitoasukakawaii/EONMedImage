# Assisted outlines in the tear editor

From a checkout with the GUI extra installed, run the following with a new output directory.

```sh
python -m scripts.tear_demo assisted-demo
eonmedimage gui
```

1. Open **Tear contour editor**. Use the absolute paths to `assisted-demo/spec.json` and `assisted-demo/edge.npz`. The second file is a synthetic bright block with deliberately different dimensions from the mask. Acknowledge the review requirement and load the files.
2. Select **Proximal** at the default pose. **Draft from mask** traces the selected gold region. Expect about 38.5 mm² (5.5 × 7 mm). This also works without an intensity volume.
3. With a 1 mm search radius and a slope threshold of 20 stored intensity units/mm, select **Snap draft to CTA edges**. Inspect the shape against the grayscale image at low label opacity. The synthetic half-contrast rectangle is 4.5 × 7 mm. An area near 31.5 mm² does not establish pointwise accuracy, especially at corners.
4. **Restore prior draft** retrieves the polygon saved immediately before assistance. Up to eight such drafts are retained per tear on the current plane. Applying a different plane clears that tear's history. Canvas Undo covers manual changes since the last assistance operation. Drag vertices, right-click to remove one or draw a new polygon. A hand-drawn polygon can also be snapped.
5. Inspect the outline and [linked projections](MEDIMG_IMAGING_10G_LINKED_TEAR.md). Only **Confirm reviewed outline for this tear** changes the exported polygon. The inspection download records assistance steps for session confirmations, including search parameters and displacement statistics at snap time. Subsequent manual edits may change the result. The [CLI replay](MEDIMG_IMAGING_10F_TEAR_EDITOR.md) measures final coordinates without rerunning assistance.

## Behaviour and limits

Mask tracing requires a single closed boundary without holes. It simplifies at one display pixel and adds handles along long edges when the 256-vertex budget permits. Snapping uses the unwindowed trilinear slice smoothed with a two-display-pixel Gaussian. It searches along each local edge bisector normal for a peak of absolute directional derivative. The search is bounded by the chosen radius, with a 5 mm upper limit. Broad peak tops use the midpoint within 1% of the peak. Flat ramps, incomplete peaks and unsupported samples can leave vertices stationary. Invalid polygons and searches with no movement leave the draft unchanged.

A stronger neighbouring edge can attract vertices. Windowing does not affect the search, but source sampling, plane orientation, field of view and noise do. Review every result against the source. This is research assistance for existing labels. It cannot locate tears in an unlabelled scan and has no clinical validation.
