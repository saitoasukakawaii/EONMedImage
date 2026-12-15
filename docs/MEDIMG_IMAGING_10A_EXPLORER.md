# Vessel section explorer

## Try a curved synthetic vessel

From the repository root, run the following commands. The generator requires a new directory.

```sh
python -m pip install '.[gui]'
python -m scripts.section_demo section-demo
eonmedimage gui
```

1. Choose **Vessel section explorer**. Enter `section-demo/spec.json`, confirm local review and click **Load section profile**. For your own data use the [section profile specification](MEDIMG_IMAGING_01_SECTION_PROFILE.md). Install the medical extra to read NRRD, MHA or NIfTI masks.
2. Move **Station** from 0 through 50. The red outline shows the sampled footprint in LPS millimetres. The point marks the current path vertex. The right image displays the exact sampled labels, with u increasing right and v increasing down. It is a label map without an intensity underlay.
3. Hide the false lumen or flap in **3D anatomy** or lower opacity to see the path. These controls affect only the surface view. Select **Area** or **Equivalent diameter** to inspect the full profile and current distance marker.
4. At station 25, open **Propose a centerline adjustment** and try a 0.5 mm shift along u. Each click adds the requested displacement in the current frame. Every frame and measurement is recomputed. Inspect the flags and neighboring sections. Undo the last shift or reset the entire path. This does not change source paths or masks.
5. Download the inspection JSON to controlled storage. It includes the source mask fingerprints, original and current coordinates, source path index and full measurement profile. Changed paths are unreviewed proposals. Reopening the input specification always reloads the original path.

## Interpretation

True and false lumen masks are required. Thrombus and flap are optional. All masks must be disjoint and aligned. Label names are supplied by the operator. No anatomy is inferred. A missing optional mask has no curve. Zero area indicates no samples for a supplied mask. Invalid sections have null measurements and leave gaps. An edge-contact image can still be inspected. A plane beyond image support has no sampled image. The fraction uses true plus false lumen area only. Equivalent diameter is the diameter of a circle of equal sampled area.

Only supplied vertices are sampled. A shift must be nonzero, no larger than the requested half width and end inside the image. A point can still be outside the lumen. At most 64 pending shifts are retained. The session holds a snapshot until reload, review withdrawal or session termination. Each mask is limited to 8 million voxels. Section sampling and 3D reconstruction retain their separate budgets. If reconstruction fails, measurements remain available. No clinical validation or treatment recommendation is implied.

## Synthetic example at station 1

The red plane on the left marks the section displayed on the right. This snapshot shows 1.02 mm of path distance, zero invalid sections out of 51, and a true-lumen fraction of 50.0% rounded to one decimal place.

![Synthetic curved vessel with true lumen, false lumen, flap and measurement table](section-explorer.png)
