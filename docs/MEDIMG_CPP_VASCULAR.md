# Reviewed vascular paths and sections · MEDIMG-CPP-13–16

## Try the synthetic bifurcation

Use a new demo directory. The optional extension is version 0.5.0 with Python API 5. The main package still defaults to the Python reference. Restart with `EONMEDIMAGE_BACKEND=python` to switch back. The existing C ABI remains version 1.

```sh
python -m pip install '.[gui,geometry,test]'
python -m pip install --upgrade ./native
python -m scripts.branch_demo branch-demo
EONMEDIMAGE_BACKEND=cpp eonmedimage gui
```

In PowerShell set `$env:EONMEDIMAGE_BACKEND = "cpp"` before running `eonmedimage gui`.

1. In **Centerline branch editor**, review and load label 1 of the local file `branch-demo/branches.npz` by absolute path.
2. Expand **Suggest terminal seeds from the mask**. Leave the threshold at zero and click **Find skeleton endpoints**. Review the three coordinates. Select the terminal nearest LPS (0, 0, 5) mm as source for this example.
3. Choose **Replace seeds with reviewed endpoints**, then **Extract centerlines**. Inspect the two paths, shared trunk and junction. A single undo restores the previous seeds. Re-extract after a seed change.
4. Optionally [inspect and cap the ports](MEDIMG_IMAGING_10L_PORTS.md) at 6 mm. Skeleton endpoints can lie inward of manually selected extremities.

## Scope and limits

- Lee thinning uses scikit-image on one six-connected label. A 26-neighbour graph skips diagonal shortcuts with occupied intermediate corners. A disconnected or cyclic graph requires manual seeds. Limits are 8 million voxels, 100,000 skeleton points and 2–33 retained endpoints. The optional one-pass length filter excludes short leaf-to-junction runs in LPS millimetres. It can discard real branches. A simple unbranched path keeps both ends. The program does not infer flow direction.
- The route kernel computes the anisotropic Euclidean distance to background including an exterior layer. One Dijkstra search shares predecessors for all targets. Each six-neighbour edge costs its physical length times the mean inverse squared clearance of its endpoints. Native queue ties use flat voxel order. Equal-cost paths may differ from scikit-image in voxel sequence or junction placement. Review the result after changing backend.
- Anatomical profiles sample the existing combined byte label map at floor(index + 0.5). The plane support and edge-contact gates remain active. Binary marching squares follows four-connected foreground, rejects holes, multiple loops and clipped boundaries, and returns row-column coordinates. Multiple anchor corrections interpolate in physical arc length with constant end displacements. Existing polygon, overlap and topology checks still apply.
- Thinning, anatomical classification, geometry review, surface cuts and file IO still use the existing Python workflow. This is research software. Synthetic checks do not establish clinical performance.

## Reproduce

```sh
EONMEDIMAGE_BACKEND=python python -m pytest -q tests/test_native_vascular.py
EONMEDIMAGE_BACKEND=cpp python -m pytest -q tests/test_native_vascular.py
python -m scripts.benchmark_vascular
```

Tests compare distances against padded SciPy EDT and path cost against MCP, exhaust the 511 nonempty padded 3×3 binary patterns and exercise the review, undo and optional VTK closure workflows. The benchmark checks both endpoints and both path costs before reporting timing. It uses a 128³ synthetic Y mask, spacing (0.6, 0.6, 1) mm, one warmup and five measured calls per backend. On Linux x86-64 with Python 3.12 the median for distance and two paths was 614.43 ms in Python and 147.99 ms with C++ enabled (4.15×). This excludes thinning, UI and surface construction. Timings vary by machine and mask.
