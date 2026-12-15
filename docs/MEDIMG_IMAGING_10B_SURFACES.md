# Full-label surface exchange

## Try the synthetic vessel

From the repository root, use new paths for the demo and archive.

```sh
python -m pip install '.[gui,geometry]'
python -m scripts.section_demo surface-demo
eonmedimage surface-export surface-demo/spec.json vessel.zip --section-spec --labels 1 2 4 --formats obj stl vtp
eonmedimage surface-verify surface-demo/spec.json vessel.zip --section-spec --labels 1 2 4 --formats obj stl vtp
```

For a single integer label volume omit `--section-spec`. Supply the actual positive IDs in the volume. The medical extra is needed for NIfTI, NRRD and MHA. OBJ and STL do not require VTK. VTP requires the geometry extra. Publication uses a hard link to avoid replacing existing files.

## Workbench

1. Load a reviewed specification in **Vessel section explorer**, or enable **Show 3D segmentation** in **Linked MPR viewer** or **Local segmentation editor**.
2. Select labels using the panel controls. The exporter ignores Plotly legend clicks, opacity, display cuts and changes to the centerline. It exports the complete selected surfaces from the current masks, including unsaved label edits in the editor.
3. Expand **Export full 3D surfaces**, select formats, click **Prepare surface ZIP** and download before changing inputs. Empty section masks are listed and omitted. No files are written to the original directory.
4. Inspect manifest.json before reuse. Keep the ZIP and reference volumes in controlled storage. A modified editor volume must be preserved separately to reproduce its export. The ZIP contains anatomy and is not anonymized.

## IDs and coordinates

Coordinates use LPS millimetres. STL and OBJ readers may require manual units and axis selection. Section masks have fixed IDs 1 true lumen, 2 false lumen, 3 thrombus, 4 flap. Missing labels never renumber the others. VTP stores unsigned 64-bit cell scalars named LabelID. OBJ has one named object. STL identity relies on the filename and manifest.

## Verification scope

The exporter checks oriented closed vertex links, positive aggregate signed volume and format round trips. STL uses float32 and rejects merged vertices, collapsed or reversed faces and a maximum vertex displacement above 0.0001 mm. OBJ and VTP round trips require exact coordinates and connectivity. Each layer records quality metrics, reconstruction level, border contact, payload SHA-256 digests and measured coordinate error.

Replay reconstructs independently from the supplied volume using the same implementation. Match the original software environment, label order and formats. The verifier compares the complete member inventory, manifest and payload hashes without extracting files. Writer or numerical library version changes can invalidate byte-level replay. A matching result confirms reproducibility only. It is not an external signature or a clinical review.

Surfaces touching image borders include artificial closure. Shared interfaces can appear twice across separate labels. This workflow does not test self-intersections or create a conforming multi-region simulation mesh. It retains the 3D preview budgets of eight labels, eight million voxels, 80,000 edge crossings and 160,000 total triangles.
