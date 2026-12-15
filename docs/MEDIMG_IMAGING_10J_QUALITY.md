# Open surface checks and STL/VTP exchange

Follow the [curved vessel walkthrough](MEDIMG_IMAGING_10I_TRACK.md) through reviewing the applied rings. Install the geometry extra for VTP with `python -m pip install '.[gui,geometry]'`. STL alone requires no VTK.

1. Under **Open surface checks**, choose STL, VTP or both. Select **Check and prepare track ZIP**. The active surface uses applied edits. Both lumina start from their original masks. The [paired editor](MEDIMG_IMAGING_10K_PAIRED.md) checks both current applied tracks on exactly the same path and station range.
2. Read the minimum triangle area in the report and the minimum mean ratio in the panel. Mean ratio is four times the square root of three times triangle area divided by the sum of squared edge lengths. One denotes an equilateral triangle. Small values indicate thin triangles. No shape acceptance threshold is imposed.
3. If contact is found, inspect the indicated station intervals and download the failure report. Face IDs are zero-based. Interval starts equal the first station plus the face ID divided by 64, rounded down. Each check lists at most 16 example pairs and counts every detected pair. Contact, including touching, blocks this mesh ZIP even if expected for the anatomy. The separate inspection JSON remains available without passing this check.
4. If the checks pass, **Download checked track ZIP** includes both meshes in the chosen formats, both track JSON files and a manifest with checks, SHA-256 hashes and sizes. Preserve the LPS millimetre convention when importing STL. VTP stores cell LabelID 1 for true lumen or 2 for false lumen. STL uses float32 coordinates. The exporter verifies facets and rejects excessive vertex error, collapse and reversed faces. It repeats active self-contact and inter-surface checks after rounding. VTP verifies coordinates, connectivity and labels by reading the output back.

## Scope of the checks

Axis-aligned bounding boxes screen candidates before triangle separating-axis tests, including coplanar axes. Shared mesh edges and vertices are allowed. The checker tests for folds beyond a shared edge and opposite-edge intersections beyond a shared vertex. Section vertex containment also checks for nested contours that do not cross the surface. A missing or ambiguous opposite lumen stops the check. More than 300,000 candidate pairs per comparison requires a shorter segment.

This floating-point screen uses a 1e-7 mm tolerance and is not a certified clearance measurement. It cannot establish anatomy, detect all volume containment between stations, validate a clinical application or establish suitability for simulation. Both ends remain open. The full-label surface download elsewhere in the explorer is independent of this workflow.
