# Measuring a reviewed tear outline

Run from the repository root with a new demo directory.

```sh
python -m pip install '.[gui]'
python -m scripts.tear_demo tear-demo
eonmedimage gui
```

1. Select **Tear contour editor** and enter the absolute path to `tear-demo/spec.json`. Use trusted local specifications only. They reference masks and optionally a centerline on the workstation. Review the files, check the acknowledgement and select **Load tear masks**.
2. Select **Proximal**. Its synthetic block measures 1.5 × 5.5 × 7 mm. Expect 57.75 mm³ and 38.5 mm² at each lumen interface. Switch to **Distal** to inspect a second opening.
3. Click around the gold region, drag to move a vertex and right-click to delete one. The closing edge is implicit. Inspect the draft perimeter, area and equal-area circle diameter alongside the 3D outline. Drafts are independent for each named tear.
4. Select **Confirm reviewed outline for this tear** to replace the saved polygon for that name. Clearing the canvas only clears the draft. Reloading the case or revoking the acknowledgement discards session edits. Download before leaving the session.
5. **Download tear inspection** saves measurements, mask fingerprints and confirmed LPS coordinates. **Download updated specification** saves the CLI input with the original file references. Save it beside the original specification so relative paths still resolve. Use a fresh report filename.

```sh
eonmedimage tear-morphometry tear-demo/tear-reviewed.json tear-demo/new-report.json
```

The new report should match the inspection file's `report` field for unchanged inputs. A reopened confirmed outline appears in 3D. Draw a new polygon to replace it.

## Interpretation and limits

The 401 × 401 view samples labels by nearest voxel on a plane through the tear centroid perpendicular to the line between lumen contact centroids. The canvas uses physical spacing. See [linked views](MEDIMG_IMAGING_10G_LINKED_TEAR.md) for optional CTA display and plane adjustments. Truncation, coincident contact centroids or missing tear samples prevent drawing. A valid draft has 3–256 vertices, stays inside image support, forms a simple polygon and covers at least one selected tear sample. This overlap check cannot establish anatomical accuracy.

Voxel face contact areas and a hand-drawn planar area can differ. Neither measures effective flow area. The geometric direction does not indicate blood flow. This research tool requires existing reviewed masks and has no clinical validation.
