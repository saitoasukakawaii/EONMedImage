# Oblique branch cuts with pre-triangulated ports

This fluid-only workflow exports the entire closed lumen in LPS millimetres. VTP carries the original label and the port IDs. The EONMesh recipe requests volume meshing and optionally local repair near the terminals. The existing [open OBJ workflow](MEDIMG_BRANCH_HANDOFF.md) remains available for `medical-build`.

## Reproduce the synthetic Y vessel

Use EONMedImage with the `geometry` extra and EONMesh with the `vtp` extra. CI pins EONMesh at `daab262aae84a7f3e9be9fda4c424514cbd516f7`. Run in a checkout with fresh output directories.

```sh
python -m scripts.branch_demo branch-demo
eonmedimage branch-capped branch-demo/branches.npz examples/branch_capped.json branch-capped
eonmedimage branch-capped-verify branch-demo/branches.npz branch-capped
eonmesh build branch-capped/eonmesh.json -o mesh-capped
eonmesh check mesh-capped
eonmesh topology mesh-capped --strict
eonmedimage branch-mesh-check branch-demo/branches.npz branch-capped mesh-capped
```

The last command checks the association between the original labels, the pre-capped surface and the actual volume mesh. To compare several spacings, see [measured cap spacing studies and 3D cell inspection](MEDIMG_BRANCH_STUDY.md).

The [input specification](../examples/branch_capped.json) uses the same three seeds as the [branch tutorial](MEDIMG_IMAGING_10L_PORTS.md). In the workbench choose **Centerline branch editor**, extract the paths, then enable **Reconstruct branch ports**. Keep the 6 mm inset, zero smoothing cycles and the original path directions. Enable **Keep exact cut planes** before building. Review the resulting rims and select the source as inlet.

Under **EONMesh geometry** choose **Closed VTP**, set the cap spacing to 0.7 mm and the target element volume to 1 mm³. Leave **Request interior Tet4 repair in EONMesh** enabled. After review, inspect the reported cap triangle quality and download the ZIP. Extract it to a fresh directory before replay or meshing. Individual preview cap selections have no effect on this export.

## Inspect the handoff

| Artifact | What to check |
|---|---|
| `geometry/lumen.vtp` | Float64 LPS coordinates in mm, uint64 cell `LabelID`, int32 cell `ModelFaceID` |
| `eonmesh.json` | Surface path, maximum-volume target, explicit `face_map`, optional repair |
| `manifest.json` | Outward directions, actual planes, area-weighted centroids, areas, cap quality, closed volume and file hashes |
| `replay.json` | Reviewed settings, seeds, backend, source and ordered wall hashes |

The wall maps from face 0 to physical tag 3. The selected inlet takes tag 1. The remaining branches take tags 100, 101, … in branch ID order. Recheck this mapping after changing roles. Use `eonmesh build` for this direct surface recipe. The `medical-check` and `medical-build` commands accept the separate open-wall contract.

Verification reconstructs the wall and caps from the original volume, regenerates the VTP and compares every artifact byte for byte. It also rejects extra files or symbolic links. Use the same backend and library versions for exact replay. The hashes detect changes but cannot authenticate the input or reviewer. Keep the volume, seeds and derived geometry in controlled storage.

## Geometry and limits

- `exact_cuts: true` keeps the requested planes, including ties at existing vertices. Default cuts retain the small outward offset near vertex ties. Exact clipping can fail for ambiguous or degenerate intersections. Inspect the resulting geometry before accepting a different inset or direction.
- Each cap uses a triangular lattice in its plane, anchored at the path point. Samples inside the polygon and farther than 0.7 times the spacing from the nearest rim vertex join the original rim vertices in a 2D Delaunay triangulation. No wall vertex is moved. Each port is limited to 65,536 lattice candidates and the combined export to 12,000 added points.
- The exporter checks the disk triangle count, rim edges, vertex coverage, orientation, area, closed vertex links, enclosed volume and surface contacts. Concave rims can defeat unconstrained triangulation. An incomplete rim, empty grid or exhausted contact budget stops export. Review spacing and the cut geometry before retrying.
- `repair: true` requests two passes of EONMesh interior relocation within two vertex rings of the port tags. The mean-ratio target is 0.35 with at most 200 attempted moves. Boundary coordinates, topology and tags stay fixed. Review `repair.json` and `quality.json`. Repair needs a valid starting mesh and cannot guarantee that every cell reaches the target.

## Local evidence

Windows x64, Python 3.13, C++ image backend and TetGen 0.8.4 produced 281 added cap vertices, 4,624 volume nodes and 16,744 positive Tet4. The inlet measured 48.5 mm², each outlet 49.1439 mm² and the enclosed volume 3,443.5 mm³. The strict topology check found one fluid component, zero open boundary edges, zero nonmanifold edges and zero orientation conflicts.

Repair moved 48 interior vertices. Mean ratio averaged 0.73082 before and 0.73114 after. The minimum remained 0.08915. The Python image backend also passed the meshing and strict topology checks. The earlier 5.75 mm axis-aligned example has different cut areas, so its mesh statistics cannot isolate the effect of this cap method. These checks cover synthetic research geometry. No solver or clinical qualification is implied.
