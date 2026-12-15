# CTA overlay and adjustable tear planes

Run these commands at the repository root with a new output directory.

```sh
python -m pip install '.[gui]'
python -m scripts.tear_demo tear-views
eonmedimage gui
```

1. Select **Tear contour editor**. Enter the absolute paths of `tear-views/spec.json` and `tear-views/intensity.npz`. The latter is a synthetic gradient. Leave the second field blank for labels alone. Review local inputs and load the masks.
2. Select **Proximal**, set **U tilt** to 12° and apply. Read the active plane caption to verify the change. U and V run right and down in the main image. The first rotation is about U and the second about the resulting V. Each angle ranges from −90° to 90°. Positive offsets move along the resulting normal in millimetres from the tear centroid.
3. Click around the gold region. The two lower views share the main image's origin and physical scale. Each shows one in-plane axis horizontally and the normal vertically. Cyan marks the drawing plane. Pink dots project draft vertices onto the line as you drag. Edit in the main view only.
4. Adjust window level, width and label opacity without changing the polygon. The window uses stored intensity units. Verify the source calibration separately. A changed plane clears that tear's draft. A rejected plane leaves the active pose and draft intact. A confirmed polygon remains saved until you explicitly confirm a replacement.
5. Follow the [review and replay steps](MEDIMG_IMAGING_10F_TEAR_EDITOR.md). The inspection download includes a session_confirmed_planes entry for each polygon confirmed during this session, with its LPS basis, origin, sampling step, adjustments and optional intensity SHA-256. The CLI specification stores physical points. It does not restore view settings or include intensity data.

## Input constraints

Use a finite 3D scalar NPZ, or install the medical extra for NIfTI, NRRD and MHA. The image must share the masks' dimensions and LPS affine. Matching grids alone cannot establish correct registration or patient identity. Check alignment before drawing. No automatic registration or DICOM series import runs here.

Intensity uses trilinear interpolation with edge replication inside the outer half voxel. Labels use nearest voxels. Purple marks locations outside image support. A plane with no samples of the selected tear is rejected. The two reference images show projections, not independent boundary measurements. Research use only.
