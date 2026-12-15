# Inspect a segmentation in 3D

From the repository root, create a small synthetic dataset and start the local workbench.

```sh
python -m pip install '.[gui,medical]'
python -m scripts.viewer_fixture preview-demo
eonmedimage gui
```

1. Select **Linked MPR viewer**. For this synthetic demonstration, enter `preview-demo/labels.npz` for both the intensity and label paths. For other data, use a real intensity volume and an aligned integer label map. Confirm permissions.
2. Set the half width to 5 mm and pixel step to 0.25 mm. Enable **Show 3D segmentation**. Expect 8 voxels for label 7 and 18 for label 300. Both touch the field boundary. The automatic closure there is artificial.
3. Drag to orbit and scroll to zoom. Set label colors and opacity independently. Choose a cut plane and reverse its side. Change the shared LPS center or enter yaw, pitch and roll in the MPR controls. The plane outlines and cut use the same physical transforms as the slice views. Outlines start hidden if the requested field exceeds twice the longest native dimension. Enable **Show MPR plane outlines** to display them. Outlines show the requested field, including regions outside the image. Moving the camera does not move the slice center.
4. For editing, switch to **Local segmentation editor** and load the same paths with allowed IDs `0 7 300`. Enable the 3D view again. At the default center, set a 0.1 mm radius and change 0 to 7. Expect 9 voxels for label 7. Undo should restore 8 and redo should restore 9. Changes are in memory until an unreviewed proposal is saved. The editor uses the LPS brush controls, not mouse painting on the mesh.
5. Use the chart camera to download the displayed view as PNG. Download the JSON for the selected complete labels, including label volume fingerprint, geometry, voxel count, voxel volume in mm³, reconstructed area in mm², component and triangle counts and border flags. Keep both files in controlled storage. The report does not grant approval.

## Interpretation and limits

The viewer reconstructs each visible class separately on the native grid. Touching classes may share an interface. Do not sum their areas to estimate an exterior area. A cut splits triangles for display and leaves the cut open. Neither clipping nor opacity changes the measurements. Area includes any artificial border closure. Voxel volume is count times the three voxel spacings. There is no smoothing, mesh export, anatomical diagnosis or clinical validation.

The preview accepts at most 8 million voxels, 256 foreground IDs, 8 selected layers, 80,000 grid edge crossings and 160,000 original triangles in total. Over-budget inputs require a smaller selection or crop. It does not silently decimate. Browser WebGL support and the optional GUI dependencies are required. Use a local browser. The rendered geometry and downloaded files may identify anatomy.
